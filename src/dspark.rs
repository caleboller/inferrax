//! Modular native 8-token DSpark / MTP speculative drafter built on `crate::ops`.
//!
//! Loads standalone `mtp.safetensors` weights (zero base-model duplication), packs the
//! 3-layer bidirectional draft transformer into the requested `QuantFormat` (`MxFp8` by
//! default), wraps `markov_w1` zero-copy from mmap, precomputes the folded per-row INT8
//! Markov head (`lm_head @ hidden_out.{weight,bias}`) once on GPU at load, and executes
//! context KV ingest + 8-token draft + batched LM head + 7 sequential GPU Markov RNN
//! steps inside a single Metal command buffer with zero CPU sync between steps.

use crate::checkpoint::Checkpoint;
use crate::linear::{Linear, NativeProjection, Packed};
use crate::ops::{OpsAttnParams, OpsBuf, OpsBuffer, OpsTape};
use crate::quant::{QuantFormat, QuantMatrix};
use half::bf16;
use memmap2::{Mmap, MmapOptions};
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::collections::HashSet;
use std::ffi::c_void;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::rc::Rc;

const PREFILL_CHUNK: usize = 1024;
const SPLIT_K_PARTS: u32 = 32;

#[derive(Clone, Debug)]
pub(crate) struct DsparkConfig {
    pub(crate) hidden: usize,
    pub(crate) num_layers: usize,
    pub(crate) nq: usize,
    pub(crate) nk: usize,
    pub(crate) head_dim: usize,
    pub(crate) inter: usize,
    pub(crate) eps: f32,
    pub(crate) rope_theta: f32,
    pub(crate) local_layers: HashSet<usize>,
    pub(crate) sliding_window: usize,
    pub(crate) block_size: usize,
    pub(crate) gamma: usize,
    pub(crate) markov_rank: usize,
    pub(crate) target_layer_ids: Vec<usize>,
    pub(crate) vocab: usize,
    pub(crate) unpadded_vocab: usize,
    pub(crate) final_logit_softcap: f32,
    pub(crate) mup_mult: f32,
}

impl DsparkConfig {
    pub(crate) fn from_checkpoint(c: &Checkpoint) -> Result<Self, String> {
        let mtp = c
            .config
            .get("mtp_config")
            .filter(|v| v.is_object())
            .ok_or_else(|| "checkpoint config.json missing mtp_config".to_owned())?;
        let text = c.text();
        let req = |obj: &Value, k: &str| -> Result<usize, String> {
            obj.get(k)
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .ok_or_else(|| format!("mtp_config missing {k}"))
        };
        let opt = |obj: &Value, k: &str, d: usize| -> usize {
            obj.get(k).and_then(Value::as_u64).map_or(d, |v| v as usize)
        };
        let opt_f32 = |obj: &Value, k: &str, d: f32| -> f32 {
            obj.get(k).and_then(Value::as_f64).map_or(d, |v| v as f32)
        };

        let hidden = req(mtp, "hidden_size")?;
        let num_layers = req(mtp, "num_hidden_layers")?;
        let nq = req(mtp, "num_attention_heads")?;
        let nk = opt(mtp, "num_key_value_heads", nq);
        let head_dim = opt(mtp, "head_dim", hidden / nq.max(1));
        let inter = req(mtp, "intermediate_size")?;
        let eps = opt_f32(mtp, "rms_norm_eps", 1e-6);
        let rope_theta = opt_f32(mtp, "rope_theta", 1_000_000.0);
        let sliding_window = opt(mtp, "sliding_window_size", 1024);
        let block_size = opt(mtp, "block_size", 8);
        if block_size < 2 || block_size > 8 {
            return Err(format!("dspark requires block_size in 2..=8, got {block_size}"));
        }
        let markov_rank = req(mtp, "markov_rank")?;
        if markov_rank == 0 || markov_rank > 512 || !markov_rank.is_multiple_of(4) {
            return Err(format!("dspark requires markov_rank in 4..=512 (mult of 4), got {markov_rank}"));
        }
        if let Some(mtype) = mtp.get("markov_head_type").and_then(Value::as_str) {
            if mtype != "rnn_hidden" {
                return Err(format!("unsupported dspark markov_head_type: {mtype}"));
            }
        }
        let mut local_layers = HashSet::new();
        if let Some(arr) = mtp.get("local_layer_ids").and_then(Value::as_array) {
            for v in arr {
                if let Some(id) = v.as_u64() {
                    local_layers.insert(id as usize);
                }
            }
        }
        let mut target_layer_ids = Vec::new();
        if let Some(arr) = mtp.get("target_layer_ids").and_then(Value::as_array) {
            for v in arr {
                if let Some(id) = v.as_u64() {
                    target_layer_ids.push(id as usize);
                }
            }
        }
        if target_layer_ids.is_empty() || target_layer_ids.len() > 4 {
            return Err(format!(
                "dspark requires 1..=4 target_layer_ids, got {}",
                target_layer_ids.len()
            ));
        }

        let vocab = req(text, "vocab_size")?;
        let unpadded_vocab = opt(text, "unpadded_vocab_size", vocab).min(vocab);
        let final_logit_softcap = opt_f32(text, "final_logit_softcapping", 0.0);
        let mup_mult = opt_f32(text, "logits_mup_width_multiplier", 0.0);

        Ok(Self {
            hidden,
            num_layers,
            nq,
            nk,
            head_dim,
            inter,
            eps,
            rope_theta,
            local_layers,
            sliding_window,
            block_size,
            gamma: block_size - 1,
            markov_rank,
            target_layer_ids,
            vocab,
            unpadded_vocab,
            final_logit_softcap,
            mup_mult,
        })
    }
}

/// Resolve either a direct `mtp.safetensors` file path or a directory containing it.
pub(crate) fn resolve_mtp_file(path: &Path) -> Option<PathBuf> {
    if path.is_file() {
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if name.ends_with(".safetensors") {
            return Some(path.to_path_buf());
        }
        return None;
    }
    let cand = path.join("mtp.safetensors");
    if cand.is_file() {
        Some(cand)
    } else {
        None
    }
}

struct QuantProj {
    _packed: Packed,
    proj: NativeProjection,
}

impl QuantProj {
    fn from_bf16(
        gpu: &Linear,
        bytes: &[u8],
        rows: usize,
        cols: usize,
        fmt: QuantFormat,
    ) -> Result<Self, String> {
        let expected_bytes = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| "dspark tensor byte size overflow".to_owned())?;
        if bytes.len() != expected_bytes {
            return Err(format!(
                "dspark BF16 tensor bytes {} != expected {expected_bytes} ([{rows}, {cols}])",
                bytes.len()
            ));
        }
        let eff_fmt = if cols.is_multiple_of(fmt.cols_alignment()) {
            fmt
        } else {
            QuantFormat::Bf16
        };
        let packed = if eff_fmt == QuantFormat::Bf16 {
            gpu.upload_quant_packed(bytes, QuantFormat::Bf16, 1.0)
                .ok_or_else(|| format!("dspark GPU upload failed for [{rows}, {cols}] BF16"))?
        } else {
            let vals = decode_bf16_vec(bytes);
            let qm = QuantMatrix::from_f32(eff_fmt, rows, cols, &vals)?;
            gpu.upload_quant_packed(qm.as_bytes(), eff_fmt, qm.tensor_scale())
                .ok_or_else(|| {
                    format!(
                        "dspark GPU upload failed for [{rows}, {cols}] {}",
                        eff_fmt.name()
                    )
                })?
        };
        let proj = NativeProjection::from_quant_packed(&packed, rows, cols)?;
        Ok(Self { _packed: packed, proj })
    }
}

fn decode_bf16_vec(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for ch in bytes.chunks_exact(2) {
        out.push(bf16::from_le_bytes([ch[0], ch[1]]).to_f32());
    }
    out
}

fn upload_f32(gpu: &Linear, vals: &[f32]) -> Result<OpsBuffer, String> {
    let mut buf = OpsBuffer::new(gpu, vals.len() * 4, true)?;
    buf.as_mut_slice::<f32>(vals.len()).copy_from_slice(vals);
    Ok(buf)
}

fn upload_bytes(gpu: &Linear, bytes: &[u8]) -> Result<OpsBuffer, String> {
    let mut buf = OpsBuffer::new(gpu, bytes.len(), true)?;
    buf.as_mut_slice::<u8>(bytes.len()).copy_from_slice(bytes);
    Ok(buf)
}

struct DraftLayer {
    is_local: bool,
    dflare_norm: OpsBuffer,
    input_norm: OpsBuffer,
    post_attn_norm: OpsBuffer,
    q_norm: OpsBuffer,
    k_norm: OpsBuffer,
    k_norm_ctx: OpsBuffer,
    q_proj: QuantProj,
    k_proj: QuantProj,
    v_proj: QuantProj,
    o_proj: QuantProj,
    k_proj_ctx: QuantProj,
    v_proj_ctx: QuantProj,
    gate_proj: QuantProj,
    up_proj: QuantProj,
    down_proj: QuantProj,
}

enum MarkovW1Storage {
    MmapZeroCopy(Packed),
    Copied(OpsBuffer),
}

impl MarkovW1Storage {
    fn as_buf(&self) -> OpsBuf {
        match self {
            Self::MmapZeroCopy(p) => OpsBuf::from_raw(p.handle.as_ptr(), p.offset as u64),
            Self::Copied(b) => b.as_buf(),
        }
    }
}

pub(crate) struct DsparkModel {
    pub(crate) cfg: DsparkConfig,
    fuse_alphas: Vec<[f32; 4]>,
    mask_embed_rows: OpsBuffer,
    final_norm: OpsBuffer,
    layers: Vec<DraftLayer>,
    markov_dflare_norm: OpsBuffer,
    // Declared BEFORE `_mmap` so Rust drops the zero-copy MTLBuffer before munmap!
    markov_w1: MarkovW1Storage,
    rnn_proj_w: OpsBuffer,
    rnn_proj_b: OpsBuffer,
    fold_w_i8: OpsBuffer,
    fold_scale: OpsBuffer,
    fold_bias: OpsBuffer,
    _mmap: Option<Mmap>,
    _file: Option<File>,
}

impl DsparkModel {
    /// Load standalone `mtp.safetensors` and precompute the folded INT8 Markov head on GPU.
    ///
    /// # Safety
    /// The safetensors file at `path` must remain unmodified while the model is alive.
    pub(crate) unsafe fn open(
        path: &Path,
        c: &Checkpoint,
        fmt: QuantFormat,
    ) -> Result<Self, String> {
        let mtp_path = resolve_mtp_file(path)
            .ok_or_else(|| format!("mtp.safetensors not found at {}", path.display()))?;
        let cfg = DsparkConfig::from_checkpoint(c)?;
        let gpu = c.gpu()?;
        let head_name = if c.has("language_model.lm_head.weight") {
            "language_model.lm_head"
        } else if c.has("lm_head.weight") {
            "lm_head"
        } else {
            "language_model.model.embed_tokens"
        };
        let lm_head = c.native_projection(head_name)?;
        if !lm_head.is_packed() {
            return Err(format!(
                "dspark: {head_name} requires GPU shared cache budget"
            ));
        }
        let file = File::open(&mtp_path)
            .map_err(|e| format!("{}: {e}", mtp_path.display()))?;
        let meta = file
            .metadata()
            .map_err(|e| format!("{}: {e}", mtp_path.display()))?;
        if !meta.is_file() || meta.len() < 8 {
            return Err(format!("not a regular safetensors file: {}", mtp_path.display()));
        }
        // SAFETY: immutable file mapped privately read-only; `_mmap` is dropped AFTER `markov_w1`.
        let mmap = unsafe { MmapOptions::new().map_copy_read_only(&file) }
            .map_err(|e| format!("mapping {}: {e}", mtp_path.display()))?;

        Self::from_safetensors_backing(cfg, gpu, lm_head, fmt, Some(file), Some(mmap), None)
    }

    /// Build a `DsparkModel` from an in-memory safetensors buffer (for unit tests).
    #[cfg(test)]
    fn from_bytes_for_test(
        cfg: DsparkConfig,
        gpu: &Linear,
        lm_head: NativeProjection,
        fmt: QuantFormat,
        bytes: &[u8],
    ) -> Result<Self, String> {
        Self::from_safetensors_backing(cfg, gpu, lm_head, fmt, None, None, Some(bytes))
    }

    fn from_safetensors_backing(
        cfg: DsparkConfig,
        gpu: &Linear,
        lm_head: NativeProjection,
        fmt: QuantFormat,
        file: Option<File>,
        mmap: Option<Mmap>,
        borrowed: Option<&[u8]>,
    ) -> Result<Self, String> {
        let raw_slice: &[u8] = match (&mmap, borrowed) {
            (Some(m), _) => m,
            (None, Some(b)) => b,
            _ => return Err("dspark: missing safetensors backing".into()),
        };
        let st = SafeTensors::deserialize(raw_slice)
            .map_err(|e| format!("dspark safetensors parse error: {e}"))?;

        let req_bf16 = |name: &str, expected_shape: &[usize]| -> Result<&[u8], String> {
            let tv = st
                .tensor(name)
                .map_err(|_| format!("dspark mtp.safetensors missing tensor: {name}"))?;
            if tv.dtype() != Dtype::BF16 {
                return Err(format!(
                    "dspark tensor {name} expected BF16, got {:?}",
                    tv.dtype()
                ));
            }
            if tv.shape() != expected_shape {
                return Err(format!(
                    "dspark tensor {name} expected shape {expected_shape:?}, got {:?}",
                    tv.shape()
                ));
            }
            Ok(tv.data())
        };

        let h = cfg.hidden;
        let n_taps = cfg.target_layer_ids.len();
        let fw_bytes = req_bf16("fuse_weight", &[cfg.num_layers + 1, n_taps])?;
        let fw_vals = decode_bf16_vec(fw_bytes);
        let mut fuse_alphas = Vec::with_capacity(cfg.num_layers + 1);
        for row in 0..=cfg.num_layers {
            let sl = &fw_vals[row * n_taps..(row + 1) * n_taps];
            let mx = sl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut exps = [0.0f32; 4];
            let mut sum = 0.0f32;
            for (k, &v) in sl.iter().enumerate() {
                let e = (v - mx).exp();
                exps[k] = e;
                sum += e;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            for e in exps.iter_mut().take(n_taps) {
                *e *= inv;
            }
            fuse_alphas.push(exps);
        }

        let mask_vals = decode_bf16_vec(req_bf16("mask_embed", &[h])?);
        let mut mask_tiled = Vec::with_capacity(cfg.gamma * h);
        for _ in 0..cfg.gamma {
            mask_tiled.extend_from_slice(&mask_vals);
        }
        let mask_embed_rows = upload_f32(gpu, &mask_tiled)?;

        let mut final_norm_vals = decode_bf16_vec(req_bf16("norm.weight", &[h])?);
        if cfg.mup_mult > 0.0 && (cfg.mup_mult - 1.0).abs() > 1e-6 {
            let inv = 1.0 / cfg.mup_mult;
            for v in &mut final_norm_vals {
                *v *= inv;
            }
        }
        let final_norm = upload_f32(gpu, &final_norm_vals)?;

        let q_dim = cfg.nq * cfg.head_dim;
        let kv_dim = cfg.nk * cfg.head_dim;
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let lp = format!("layers.{i}");
            let ap = format!("{lp}.self_attn");
            let mp = format!("{lp}.mlp");
            layers.push(DraftLayer {
                is_local: cfg.local_layers.contains(&i),
                dflare_norm: upload_f32(
                    gpu,
                    &decode_bf16_vec(req_bf16(&format!("{lp}.dflare_norm.weight"), &[h])?),
                )?,
                input_norm: upload_f32(
                    gpu,
                    &decode_bf16_vec(req_bf16(&format!("{lp}.input_layernorm.weight"), &[h])?),
                )?,
                post_attn_norm: upload_f32(
                    gpu,
                    &decode_bf16_vec(req_bf16(
                        &format!("{lp}.post_attention_layernorm.weight"),
                        &[h],
                    )?),
                )?,
                q_norm: upload_f32(
                    gpu,
                    &decode_bf16_vec(req_bf16(&format!("{ap}.q_norm.weight"), &[cfg.head_dim])?),
                )?,
                k_norm: upload_f32(
                    gpu,
                    &decode_bf16_vec(req_bf16(&format!("{ap}.k_norm.weight"), &[cfg.head_dim])?),
                )?,
                k_norm_ctx: upload_f32(
                    gpu,
                    &decode_bf16_vec(req_bf16(
                        &format!("{ap}.k_norm_ctx.weight"),
                        &[cfg.head_dim],
                    )?),
                )?,
                q_proj: QuantProj::from_bf16(
                    gpu,
                    req_bf16(&format!("{ap}.q_proj.weight"), &[q_dim, h])?,
                    q_dim,
                    h,
                    fmt,
                )?,
                k_proj: QuantProj::from_bf16(
                    gpu,
                    req_bf16(&format!("{ap}.k_proj.weight"), &[kv_dim, h])?,
                    kv_dim,
                    h,
                    fmt,
                )?,
                v_proj: QuantProj::from_bf16(
                    gpu,
                    req_bf16(&format!("{ap}.v_proj.weight"), &[kv_dim, h])?,
                    kv_dim,
                    h,
                    fmt,
                )?,
                o_proj: QuantProj::from_bf16(
                    gpu,
                    req_bf16(&format!("{ap}.o_proj.weight"), &[h, q_dim])?,
                    h,
                    q_dim,
                    fmt,
                )?,
                k_proj_ctx: QuantProj::from_bf16(
                    gpu,
                    req_bf16(&format!("{ap}.k_proj_ctx.weight"), &[kv_dim, h])?,
                    kv_dim,
                    h,
                    fmt,
                )?,
                v_proj_ctx: QuantProj::from_bf16(
                    gpu,
                    req_bf16(&format!("{ap}.v_proj_ctx.weight"), &[kv_dim, h])?,
                    kv_dim,
                    h,
                    fmt,
                )?,
                gate_proj: QuantProj::from_bf16(
                    gpu,
                    req_bf16(&format!("{mp}.gate_proj.weight"), &[cfg.inter, h])?,
                    cfg.inter,
                    h,
                    fmt,
                )?,
                up_proj: QuantProj::from_bf16(
                    gpu,
                    req_bf16(&format!("{mp}.up_proj.weight"), &[cfg.inter, h])?,
                    cfg.inter,
                    h,
                    fmt,
                )?,
                down_proj: QuantProj::from_bf16(
                    gpu,
                    req_bf16(&format!("{mp}.down_proj.weight"), &[h, cfg.inter])?,
                    h,
                    cfg.inter,
                    fmt,
                )?,
            });
        }

        let rank = cfg.markov_rank;
        let markov_dflare_norm = upload_f32(
            gpu,
            &decode_bf16_vec(req_bf16("markov_head.dflare_norm.weight", &[h])?),
        )?;

        let w1_tv = st
            .tensor("markov_head.markov_w1.weight")
            .map_err(|_| "dspark mtp.safetensors missing markov_head.markov_w1.weight".to_owned())?;
        if w1_tv.dtype() != Dtype::BF16
            || w1_tv.shape().len() != 2
            || w1_tv.shape()[0] < cfg.unpadded_vocab
            || w1_tv.shape()[1] != rank
        {
            return Err(format!(
                "dspark markov_w1 invalid shape/dtype: {:?} {:?}",
                w1_tv.dtype(),
                w1_tv.shape()
            ));
        }
        let markov_w1 = if mmap.is_some() {
            // SAFETY: `_mmap` stays alive inside `Self` and is declared AFTER `markov_w1`.
            match unsafe { gpu.wrap_readonly(w1_tv.data()) } {
                Some(p) => MarkovW1Storage::MmapZeroCopy(p),
                None => MarkovW1Storage::Copied(upload_bytes(gpu, w1_tv.data())?),
            }
        } else {
            MarkovW1Storage::Copied(upload_bytes(gpu, w1_tv.data())?)
        };

        let rnn_cols = 2 * rank + 2 * h;
        let rnn_w_bytes = req_bf16("markov_head.rnn_proj.weight", &[3 * rank, rnn_cols])?;
        let rnn_proj_w = upload_bytes(gpu, rnn_w_bytes)?;
        let rnn_b_vals = decode_bf16_vec(req_bf16("markov_head.rnn_proj.bias", &[3 * rank])?);
        let rnn_proj_b = upload_f32(gpu, &rnn_b_vals)?;

        // Precompute folded head:
        //   fold_w[v, r] = (lm_head @ hidden_out.weight)[v, r]   -> per-row symmetric INT8
        //   fold_bias[v] = (lm_head @ hidden_out.bias)[v]        -> FP32
        // Two-pass 32-row chunked GPU projection keeps peak temporary RAM <= 26 MiB!
        let ho_w = decode_bf16_vec(req_bf16("markov_head.hidden_out.weight", &[h, rank])?);
        let ho_b = decode_bf16_vec(req_bf16("markov_head.hidden_out.bias", &[h])?);
        let (fold_w_i8, fold_scale, fold_bias) =
            precompute_folded_head(gpu, lm_head, &ho_w, &ho_b, &cfg)?;

        Ok(Self {
            cfg,
            fuse_alphas,
            mask_embed_rows,
            final_norm,
            layers,
            markov_dflare_norm,
            markov_w1,
            rnn_proj_w,
            rnn_proj_b,
            fold_w_i8,
            fold_scale,
            fold_bias,
            _mmap: mmap,
            _file: file,
        })
    }
}

fn precompute_folded_head(
    gpu: &Linear,
    lm_head: NativeProjection,
    ho_w: &[f32], // [hidden, rank] row-major
    ho_b: &[f32], // [hidden]
    cfg: &DsparkConfig,
) -> Result<(OpsBuffer, OpsBuffer, OpsBuffer), String> {
    let h = cfg.hidden;
    let rank = cfg.markov_rank;
    let vocab = cfg.vocab;
    let unpadded = cfg.unpadded_vocab;
    let scale_inv = if cfg.mup_mult > 0.0 && (cfg.mup_mult - 1.0).abs() > 1e-6 {
        1.0 / cfg.mup_mult
    } else {
        1.0
    };
    const CHUNK: usize = 32;
    let use_nax = lm_head.is_affine4_g64();

    let mut x_buf = OpsBuffer::new(gpu, CHUNK * h * 4, true)?;
    let x_h = OpsBuffer::new(gpu, CHUNK * h * 2, false)?;
    let x_sum = OpsBuffer::new(gpu, CHUNK * (h / 64).max(1) * 4, false)?;
    let y_buf = OpsBuffer::new(gpu, CHUNK * vocab * 4, true)?;
    let mut tape = OpsTape::default();

    let run_chunk = |tape: &mut OpsTape, x_buf: &OpsBuffer, y_buf: &OpsBuffer, m: usize| -> Result<(), String> {
        tape.clear();
        let nax = use_nax && m >= 16;
        if nax {
            tape.prep_half_sum(x_buf.as_buf(), x_h.as_buf(), x_sum.as_buf(), m, h);
        }
        tape.project(
            lm_head,
            x_buf.as_buf(),
            x_h.as_buf(),
            x_sum.as_buf(),
            y_buf.as_buf(),
            m,
            nax,
        );
        tape.execute(gpu, &[])
    };

    // 1) fold_bias[unpadded] = (lm_head @ hidden_out.bias) / mup_mult
    {
        let xs = x_buf.as_mut_slice::<f32>(h);
        for d in 0..h {
            xs[d] = ho_b[d] * scale_inv;
        }
        run_chunk(&mut tape, &x_buf, &y_buf, 1)?;
    }
    let mut fold_bias_buf = OpsBuffer::new(gpu, unpadded * 4, true)?;
    fold_bias_buf
        .as_mut_slice::<f32>(unpadded)
        .copy_from_slice(&y_buf.as_slice::<f32>(vocab)[..unpadded]);

    // 2) Pass 1: find per-vocab-row amax across all `rank` columns of `lm_head @ hidden_out.weight`
    let mut amax = vec![0.0f32; unpadded];
    for r0 in (0..rank).step_by(CHUNK) {
        let m = (rank - r0).min(CHUNK);
        {
            let xs = x_buf.as_mut_slice::<f32>(m * h);
            for k in 0..m {
                let col = r0 + k;
                let row_dst = &mut xs[k * h..(k + 1) * h];
                for d in 0..h {
                    row_dst[d] = ho_w[d * rank + col] * scale_inv;
                }
            }
        }
        run_chunk(&mut tape, &x_buf, &y_buf, m)?;
        let ys = y_buf.as_slice::<f32>(m * vocab);
        for k in 0..m {
            let yrow = &ys[k * vocab..k * vocab + unpadded];
            for v in 0..unpadded {
                let a = yrow[v].abs();
                if a > amax[v] {
                    amax[v] = a;
                }
            }
        }
    }

    let mut fold_scale_buf = OpsBuffer::new(gpu, unpadded * 4, true)?;
    let mut inv_scales = vec![0.0f32; unpadded];
    {
        let sc_dst = fold_scale_buf.as_mut_slice::<f32>(unpadded);
        for v in 0..unpadded {
            let sc = if amax[v] > 0.0 { amax[v] / 127.0 } else { 1.0 };
            sc_dst[v] = sc;
            inv_scales[v] = if amax[v] > 0.0 { 127.0 / amax[v] } else { 0.0 };
        }
    }

    // 3) Pass 2: quantize each 32-col chunk directly into `fold_w_i8[unpadded, rank]`
    let mut fold_w_buf = OpsBuffer::new(gpu, unpadded * rank, true)?;
    let w_dst = fold_w_buf.as_mut_slice::<i8>(unpadded * rank);
    for r0 in (0..rank).step_by(CHUNK) {
        let m = (rank - r0).min(CHUNK);
        {
            let xs = x_buf.as_mut_slice::<f32>(m * h);
            for k in 0..m {
                let col = r0 + k;
                let row_dst = &mut xs[k * h..(k + 1) * h];
                for d in 0..h {
                    row_dst[d] = ho_w[d * rank + col] * scale_inv;
                }
            }
        }
        run_chunk(&mut tape, &x_buf, &y_buf, m)?;
        let ys = y_buf.as_slice::<f32>(m * vocab);
        for v in 0..unpadded {
            let inv = inv_scales[v];
            let dst_off = v * rank + r0;
            for k in 0..m {
                let q = (ys[k * vocab + v] * inv).round().clamp(-127.0, 127.0) as i8;
                w_dst[dst_off + k] = q;
            }
        }
    }

    Ok((fold_w_buf, fold_scale_buf, fold_bias_buf))
}

struct DraftLayerKv {
    is_local: bool,
    nk: usize,
    hd: usize,
    kv_int8: bool,
    kv_cap: usize,
    k_cache: OpsBuffer,
    v_cache: OpsBuffer,
    k_scales: Option<OpsBuffer>,
    v_scales: Option<OpsBuffer>,
}

impl DraftLayerKv {
    fn new(
        gpu: &Linear,
        is_local: bool,
        nk: usize,
        hd: usize,
        sliding: usize,
        kv_int8: bool,
    ) -> Result<Self, String> {
        let kv_cap = if is_local {
            (sliding + PREFILL_CHUNK).next_power_of_two()
        } else {
            256
        };
        let elem = if kv_int8 { 1 } else { 2 };
        let kv_bytes = kv_cap * nk * hd * elem;
        let k_cache = OpsBuffer::new(gpu, kv_bytes, false)?;
        let v_cache = OpsBuffer::new(gpu, kv_bytes, false)?;
        let (k_scales, v_scales) = if kv_int8 {
            (
                Some(OpsBuffer::new(gpu, kv_cap * nk * 2, false)?),
                Some(OpsBuffer::new(gpu, kv_cap * nk * 2, false)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            is_local,
            nk,
            hd,
            kv_int8,
            kv_cap,
            k_cache,
            v_cache,
            k_scales,
            v_scales,
        })
    }

    fn ensure_cap(&mut self, gpu: &Linear, need_pos: usize, used_pos: usize) -> Result<(), String> {
        if self.is_local || need_pos <= self.kv_cap {
            return Ok(());
        }
        let mut new_cap = self.kv_cap.max(256);
        while new_cap < need_pos {
            new_cap *= 2;
        }
        let elem = if self.kv_int8 { 1 } else { 2 };
        let new_k = OpsBuffer::new(gpu, new_cap * self.nk * self.hd * elem, false)?;
        let new_v = OpsBuffer::new(gpu, new_cap * self.nk * self.hd * elem, false)?;
        let mut tape = OpsTape::default();
        let copy_kv = used_pos * self.nk * self.hd * elem;
        if copy_kv > 0 {
            tape.copy_buf(self.k_cache.as_buf(), new_k.as_buf(), copy_kv);
            tape.copy_buf(self.v_cache.as_buf(), new_v.as_buf(), copy_kv);
        }
        let (new_ks, new_vs) = if self.kv_int8 {
            let ks = OpsBuffer::new(gpu, new_cap * self.nk * 2, false)?;
            let vs = OpsBuffer::new(gpu, new_cap * self.nk * 2, false)?;
            let copy_sc = used_pos * self.nk * 2;
            if copy_sc > 0 {
                tape.copy_buf(self.k_scales.as_ref().unwrap().as_buf(), ks.as_buf(), copy_sc);
                tape.copy_buf(self.v_scales.as_ref().unwrap().as_buf(), vs.as_buf(), copy_sc);
            }
            (Some(ks), Some(vs))
        } else {
            (None, None)
        };
        if !tape.is_empty() {
            tape.execute(gpu, &[])?;
        }
        self.k_cache = new_k;
        self.v_cache = new_v;
        self.k_scales = new_ks;
        self.v_scales = new_vs;
        self.kv_cap = new_cap;
        Ok(())
    }

    fn raw_ptrs(&self, out: &mut Vec<*mut c_void>) {
        out.push(self.k_cache.raw());
        out.push(self.v_cache.raw());
        if let (Some(ks), Some(vs)) = (&self.k_scales, &self.v_scales) {
            out.push(ks.raw());
            out.push(vs.raw());
        }
    }
}

pub(crate) struct DsparkSession {
    model: Rc<DsparkModel>,
    kv_int8: bool,
    pub(crate) ctx_pos: usize,
    kvs: Vec<DraftLayerKv>,
    f_rnn: OpsBuffer,
    // Growable ingest scratch (resized up to PREFILL_CHUNK)
    ingest_cap: usize,
    ctx_h: OpsBuffer,
    ctx_xh: OpsBuffer,
    ctx_xsum: OpsBuffer,
    ctx_k: OpsBuffer,
    ctx_v: OpsBuffer,
    // Fixed block_size draft scratch
    anchor_raw: OpsBuffer,
    x_cur: OpsBuffer,
    x_norm: OpsBuffer,
    x_h: OpsBuffer,
    x_sum: OpsBuffer,
    q_buf: OpsBuffer,
    k_buf: OpsBuffer,
    v_buf: OpsBuffer,
    attn_out: OpsBuffer,
    o_out: OpsBuffer,
    part_ml: OpsBuffer,
    part_o: OpsBuffer,
    mlp_gate: OpsBuffer,
    mlp_up: OpsBuffer,
    mlp_out: OpsBuffer,
    draft_h: OpsBuffer,
    base_logits_f16: OpsBuffer,
    logits_fallback: OpsBuffer,
    state_buf: [OpsBuffer; 2],
    latent_buf: OpsBuffer,
    tok_seq: OpsBuffer,
    win_ids: OpsBuffer,
    win_vals: OpsBuffer,
}

impl DsparkSession {
    pub(crate) fn new(
        model: Rc<DsparkModel>,
        gpu: &Linear,
        kv_int8: bool,
    ) -> Result<Self, String> {
        let cfg = model.cfg.clone();
        let h = cfg.hidden;
        let bs = cfg.block_size;
        let q_dim = cfg.nq * cfg.head_dim;
        let kv_dim = cfg.nk * cfg.head_dim;
        let max_dim = h.max(q_dim).max(cfg.inter);
        let n_tiles = (cfg.unpadded_vocab + 511) / 512;

        let mut kvs = Vec::with_capacity(cfg.num_layers);
        for l in &model.layers {
            kvs.push(DraftLayerKv::new(
                gpu,
                l.is_local,
                cfg.nk,
                cfg.head_dim,
                cfg.sliding_window,
                kv_int8,
            )?);
        }
        let f_rnn = OpsBuffer::new(gpu, h * 4, false)?;
        let ingest_cap = bs;
        Ok(Self {
            model,
            kv_int8,
            ctx_pos: 0,
            kvs,
            f_rnn,
            ingest_cap,
            ctx_h: OpsBuffer::new(gpu, ingest_cap * h * 4, false)?,
            ctx_xh: OpsBuffer::new(gpu, ingest_cap * h * 2, false)?,
            ctx_xsum: OpsBuffer::new(gpu, ingest_cap * (h / 64).max(1) * 4, false)?,
            ctx_k: OpsBuffer::new(gpu, ingest_cap * kv_dim * 4, false)?,
            ctx_v: OpsBuffer::new(gpu, ingest_cap * kv_dim * 4, false)?,
            anchor_raw: OpsBuffer::new(gpu, h * 4, true)?,
            x_cur: OpsBuffer::new(gpu, bs * h * 4, false)?,
            x_norm: OpsBuffer::new(gpu, bs * h * 4, false)?,
            x_h: OpsBuffer::new(gpu, bs * max_dim * 2, false)?,
            x_sum: OpsBuffer::new(gpu, bs * (max_dim / 64).max(1) * 4, false)?,
            q_buf: OpsBuffer::new(gpu, bs * q_dim * 4, false)?,
            k_buf: OpsBuffer::new(gpu, bs * kv_dim * 4, false)?,
            v_buf: OpsBuffer::new(gpu, bs * kv_dim * 4, false)?,
            attn_out: OpsBuffer::new(gpu, bs * q_dim * 4, false)?,
            o_out: OpsBuffer::new(gpu, bs * h * 4, false)?,
            part_ml: OpsBuffer::new(gpu, bs * cfg.nq * (SPLIT_K_PARTS as usize) * 8, false)?,
            part_o: OpsBuffer::new(
                gpu,
                bs * cfg.nq * (SPLIT_K_PARTS as usize) * cfg.head_dim * 4,
                false,
            )?,
            mlp_gate: OpsBuffer::new(gpu, bs * cfg.inter * 4, false)?,
            mlp_up: OpsBuffer::new(gpu, bs * cfg.inter * 4, false)?,
            mlp_out: OpsBuffer::new(gpu, bs * h * 4, false)?,
            draft_h: OpsBuffer::new(gpu, bs * h * 4, false)?,
            base_logits_f16: OpsBuffer::new(gpu, cfg.gamma * cfg.unpadded_vocab * 2, false)?,
            logits_fallback: OpsBuffer::new(gpu, cfg.vocab * 4, false)?,
            state_buf: [
                OpsBuffer::new(gpu, cfg.markov_rank * 4, false)?,
                OpsBuffer::new(gpu, cfg.markov_rank * 4, false)?,
            ],
            latent_buf: OpsBuffer::new(gpu, cfg.markov_rank * 4, false)?,
            tok_seq: OpsBuffer::new(gpu, bs * 4, true)?,
            win_ids: OpsBuffer::new(gpu, n_tiles * 4, false)?,
            win_vals: OpsBuffer::new(gpu, n_tiles * 4, false)?,
        })
    }

    pub(crate) fn model(&self) -> &Rc<DsparkModel> {
        &self.model
    }

    pub(crate) fn target_layer_ids(&self) -> &[usize] {
        &self.model.cfg.target_layer_ids
    }

    pub(crate) fn max_drafts(&self) -> usize {
        self.model.cfg.gamma
    }

    /// Ensure ingest scratch and KV caches can hold `base_pos + count + block_size`.
    pub(crate) fn prepare_ingest(
        &mut self,
        gpu: &Linear,
        base_pos: usize,
        count: usize,
    ) -> Result<(), String> {
        let cfg = &self.model.cfg;
        if count > self.ingest_cap {
            let new_cap = count.next_power_of_two();
            let h = cfg.hidden;
            let kv_dim = cfg.nk * cfg.head_dim;
            self.ctx_h = OpsBuffer::new(gpu, new_cap * h * 4, false)?;
            self.ctx_xh = OpsBuffer::new(gpu, new_cap * h * 2, false)?;
            self.ctx_xsum = OpsBuffer::new(gpu, new_cap * (h / 64).max(1) * 4, false)?;
            self.ctx_k = OpsBuffer::new(gpu, new_cap * kv_dim * 4, false)?;
            self.ctx_v = OpsBuffer::new(gpu, new_cap * kv_dim * 4, false)?;
            self.ingest_cap = new_cap;
        }
        let need_pos = base_pos + count + cfg.block_size;
        for kv in &mut self.kvs {
            kv.ensure_cap(gpu, need_pos, self.ctx_pos)?;
        }
        Ok(())
    }

    /// Encode target-tap context KV ingestion (`base_pos .. base_pos + count`) + `f_rnn` update.
    /// `taps` has layout `[n_taps, tap_stride_rows, hidden]` (`tap_stride_rows >= count`).
    pub(crate) fn encode_ingest(
        &mut self,
        tape: &mut OpsTape,
        taps: OpsBuf,
        base_pos: usize,
        count: usize,
        tap_stride_rows: usize,
        update_f_rnn: bool,
    ) {
        if count == 0 {
            return;
        }
        let cfg = &self.model.cfg;
        let h = cfg.hidden;
        let n_taps = cfg.target_layer_ids.len();
        let use_nax = count >= 16;

        for (i, layer) in self.model.layers.iter().enumerate() {
            tape.mix_rms_norm(
                taps,
                layer.dflare_norm.as_buf(),
                self.ctx_h.as_buf(),
                count,
                h,
                n_taps,
                tap_stride_rows,
                self.model.fuse_alphas[i],
                cfg.eps,
            );
            if use_nax {
                tape.prep_half_sum(
                    self.ctx_h.as_buf(),
                    self.ctx_xh.as_buf(),
                    self.ctx_xsum.as_buf(),
                    count,
                    h,
                );
            }
            tape.project(
                layer.k_proj_ctx.proj,
                self.ctx_h.as_buf(),
                self.ctx_xh.as_buf(),
                self.ctx_xsum.as_buf(),
                self.ctx_k.as_buf(),
                count,
                use_nax,
            );
            tape.project(
                layer.v_proj_ctx.proj,
                self.ctx_h.as_buf(),
                self.ctx_xh.as_buf(),
                self.ctx_xsum.as_buf(),
                self.ctx_v.as_buf(),
                count,
                use_nax,
            );
            tape.qk_norm_rope(
                self.ctx_k.as_buf(),
                Some(layer.k_norm_ctx.as_buf()),
                count,
                cfg.nk,
                cfg.head_dim,
                base_pos,
                cfg.eps,
                cfg.rope_theta,
            );
            let kv = &self.kvs[i];
            let kv_p = OpsAttnParams {
                count: count as u32,
                base_pos: base_pos as u32,
                nq: cfg.nq as u32,
                nk: cfg.nk as u32,
                head_dim: cfg.head_dim as u32,
                kv_cap: kv.kv_cap as u32,
                sliding: if layer.is_local { cfg.sliding_window as u32 } else { 0 },
                d_rel: 0,
                rel_extent: 0,
                has_sink: 0,
                has_gate: 0,
                kv_int8: u32::from(self.kv_int8),
                scale: (cfg.head_dim as f32).sqrt().recip(),
                splits: SPLIT_K_PARTS,
                k_clip_thresh: 0.0,
                v_norm_eps: 0.0,
            };
            tape.kv_write(
                self.ctx_k.as_buf(),
                self.ctx_v.as_buf(),
                kv.k_cache.as_buf(),
                kv.v_cache.as_buf(),
                kv.k_scales.as_ref().map(OpsBuffer::as_buf),
                kv.v_scales.as_ref().map(OpsBuffer::as_buf),
                kv_p,
            );
        }

        if update_f_rnn {
            let last_taps = taps.at((count - 1) * h * 4);
            tape.mix_rms_norm(
                last_taps,
                self.model.markov_dflare_norm.as_buf(),
                self.f_rnn.as_buf(),
                1,
                h,
                n_taps,
                tap_stride_rows,
                self.model.fuse_alphas[cfg.num_layers],
                cfg.eps,
            );
        }
        self.ctx_pos = base_pos + count;
    }

    /// Encode the full 8-token bidirectional draft forward + batched LM head +
    /// `n_drafts` sequential GPU Markov RNN steps into `tape` (zero CPU sync!).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_propose(
        &mut self,
        tape: &mut OpsTape,
        embed_norm: OpsBuf,
        lm_head: NativeProjection,
        anchor_token: u32,
        anchor_emb: &[f32],
        n_drafts: usize,
    ) {
        let cfg = &self.model.cfg;
        let h = cfg.hidden;
        let bs = cfg.block_size;
        let n_drafts = n_drafts.clamp(1, cfg.gamma);

        // Host UMA staging before CB commit: anchor embedding + tok_seq[0] = anchor_token.
        self.anchor_raw.as_mut_slice::<f32>(h).copy_from_slice(anchor_emb);
        self.tok_seq.as_mut_slice::<u32>(bs)[0] = anchor_token;

        // H[0] = embed_norm(embed_tokens[anchor]); H[1..bs] = mask_embed
        tape.rms_norm(
            self.anchor_raw.as_buf(),
            None,
            Some(embed_norm),
            self.x_cur.as_buf(),
            1,
            h,
            cfg.eps,
            0.0,
        );
        tape.copy_buf(
            self.model.mask_embed_rows.as_buf(),
            self.x_cur.at(h * 4),
            cfg.gamma * h * 4,
        );

        let base_pos = self.ctx_pos;
        for (i, layer) in self.model.layers.iter().enumerate() {
            tape.rms_norm(
                self.x_cur.as_buf(),
                None,
                Some(layer.input_norm.as_buf()),
                self.x_norm.as_buf(),
                bs,
                h,
                cfg.eps,
                0.0,
            );
            tape.project(
                layer.q_proj.proj,
                self.x_norm.as_buf(),
                OpsBuf::NULL,
                OpsBuf::NULL,
                self.q_buf.as_buf(),
                bs,
                false,
            );
            tape.project(
                layer.k_proj.proj,
                self.x_norm.as_buf(),
                OpsBuf::NULL,
                OpsBuf::NULL,
                self.k_buf.as_buf(),
                bs,
                false,
            );
            tape.project(
                layer.v_proj.proj,
                self.x_norm.as_buf(),
                OpsBuf::NULL,
                OpsBuf::NULL,
                self.v_buf.as_buf(),
                bs,
                false,
            );
            tape.qk_norm_rope(
                self.q_buf.as_buf(),
                Some(layer.q_norm.as_buf()),
                bs,
                cfg.nq,
                cfg.head_dim,
                base_pos,
                cfg.eps,
                cfg.rope_theta,
            );
            tape.qk_norm_rope(
                self.k_buf.as_buf(),
                Some(layer.k_norm.as_buf()),
                bs,
                cfg.nk,
                cfg.head_dim,
                base_pos,
                cfg.eps,
                cfg.rope_theta,
            );

            let kv = &self.kvs[i];
            let attn_p = OpsAttnParams {
                count: bs as u32,
                base_pos: base_pos as u32,
                nq: cfg.nq as u32,
                nk: cfg.nk as u32,
                head_dim: cfg.head_dim as u32,
                kv_cap: kv.kv_cap as u32,
                sliding: if layer.is_local { cfg.sliding_window as u32 } else { 0 },
                d_rel: 0,
                rel_extent: 0,
                has_sink: 2, // bit 0 = 0 (no sink), bit 1 = 1 (bidirectional + window_anchor_at_start)
                has_gate: 0,
                kv_int8: u32::from(self.kv_int8),
                scale: (cfg.head_dim as f32).sqrt().recip(),
                splits: SPLIT_K_PARTS,
                k_clip_thresh: 0.0,
                v_norm_eps: 0.0,
            };
            tape.kv_write(
                self.k_buf.as_buf(),
                self.v_buf.as_buf(),
                kv.k_cache.as_buf(),
                kv.v_cache.as_buf(),
                kv.k_scales.as_ref().map(OpsBuffer::as_buf),
                kv.v_scales.as_ref().map(OpsBuffer::as_buf),
                attn_p,
            );
            tape.attn_flash(
                self.q_buf.as_buf(),
                kv.k_cache.as_buf(),
                kv.v_cache.as_buf(),
                kv.k_scales.as_ref().map(OpsBuffer::as_buf),
                kv.v_scales.as_ref().map(OpsBuffer::as_buf),
                None,
                None,
                None,
                None,
                self.attn_out.as_buf(),
                Some(self.part_ml.as_buf()),
                Some(self.part_o.as_buf()),
                attn_p,
            );
            tape.project(
                layer.o_proj.proj,
                self.attn_out.as_buf(),
                OpsBuf::NULL,
                OpsBuf::NULL,
                self.o_out.as_buf(),
                bs,
                false,
            );
            tape.add_resid(self.x_cur.as_buf(), self.o_out.as_buf(), bs * h);

            tape.rms_norm(
                self.x_cur.as_buf(),
                None,
                Some(layer.post_attn_norm.as_buf()),
                self.x_norm.as_buf(),
                bs,
                h,
                cfg.eps,
                0.0,
            );
            tape.project(
                layer.gate_proj.proj,
                self.x_norm.as_buf(),
                OpsBuf::NULL,
                OpsBuf::NULL,
                self.mlp_gate.as_buf(),
                bs,
                false,
            );
            tape.project(
                layer.up_proj.proj,
                self.x_norm.as_buf(),
                OpsBuf::NULL,
                OpsBuf::NULL,
                self.mlp_up.as_buf(),
                bs,
                false,
            );
            tape.swiglu_mul(
                self.mlp_gate.as_buf(),
                self.mlp_up.as_buf(),
                self.mlp_gate.as_buf(),
                bs * cfg.inter,
            );
            tape.project(
                layer.down_proj.proj,
                self.mlp_gate.as_buf(),
                OpsBuf::NULL,
                OpsBuf::NULL,
                self.mlp_out.as_buf(),
                bs,
                false,
            );
            tape.add_resid(self.x_cur.as_buf(), self.mlp_out.as_buf(), bs * h);
        }

        // Final draft RMSNorm
        tape.rms_norm(
            self.x_cur.as_buf(),
            None,
            Some(self.model.final_norm.as_buf()),
            self.draft_h.as_buf(),
            bs,
            h,
            cfg.eps,
            0.0,
        );

        // Project draft_h[1 .. 1 + n_drafts] through target lm_head ONCE -> FP16 base_logits!
        let dh_pred = self.draft_h.at(h * 4);
        let n_tiles = (cfg.unpadded_vocab + 511) / 512;
        tape.lm_head_batch(
            lm_head,
            dh_pred,
            self.x_h.as_buf(),
            self.x_sum.as_buf(),
            None,
            None,
            Some(self.base_logits_f16.as_buf()),
            self.logits_fallback.as_buf(),
            n_drafts,
            h,
            cfg.vocab,
            cfg.unpadded_vocab,
            true,
            0.0,
            n_tiles,
        );

        // Sequential GPU Markov RNN steps: step s reads tok_seq[s], writes tok_seq[s + 1]
        let w1_buf = self.model.markov_w1.as_buf();
        for step in 0..n_drafts {
            let st_in = self.state_buf[step & 1].as_buf();
            let st_out = self.state_buf[(step + 1) & 1].as_buf();
            tape.dspark_step(
                st_in,
                self.tok_seq.as_buf(),
                w1_buf,
                dh_pred,
                self.f_rnn.as_buf(),
                self.model.rnn_proj_w.as_buf(),
                self.model.rnn_proj_b.as_buf(),
                st_out,
                self.latent_buf.as_buf(),
                self.base_logits_f16.as_buf(),
                self.model.fold_w_i8.as_buf(),
                self.model.fold_scale.as_buf(),
                self.model.fold_bias.as_buf(),
                self.win_ids.as_buf(),
                self.win_vals.as_buf(),
                step,
                cfg.markov_rank,
                h,
                cfg.unpadded_vocab,
                cfg.final_logit_softcap,
            );
        }
    }

    pub(crate) fn read_drafts(&self, n_drafts: usize) -> Vec<u32> {
        let n = n_drafts.clamp(1, self.model.cfg.gamma);
        self.tok_seq.as_slice::<u32>(1 + n)[1..=n].to_vec()
    }

    pub(crate) fn kv_caps(&self) -> Vec<usize> {
        self.kvs.iter().map(|kv| kv.kv_cap).collect()
    }

    pub(crate) fn ensure_caps_for_restore(
        &mut self,
        gpu: &Linear,
        caps: &[usize],
    ) -> bool {
        if caps.len() != self.kvs.len() {
            return false;
        }
        for (kv, &cap) in self.kvs.iter_mut().zip(caps) {
            if kv.kv_cap != cap && (kv.ensure_cap(gpu, cap, 0).is_err() || kv.kv_cap != cap) {
                return false;
            }
        }
        true
    }

    pub(crate) fn raw_ptrs(&self, out: &mut Vec<*mut c_void>) {
        for kv in &self.kvs {
            kv.raw_ptrs(out);
        }
        out.push(self.f_rnn.raw());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::{TensorView, serialize};
    use std::collections::HashMap;

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
            out.push(bf16::from_f32(u * scale).to_f32());
        }
        out
    }

    fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut b = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            b.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        b
    }

    fn cpu_rms_norm(x: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
        let n = x.len();
        let sq: f32 = x.iter().map(|v| v * v).sum::<f32>() / (n as f32);
        let inv = (sq + eps).sqrt().recip();
        x.iter().zip(gamma).map(|(&v, &g)| v * inv * g).collect()
    }

    fn cpu_matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0.0f32; rows];
        for r in 0..rows {
            let mut acc = 0.0f32;
            for c in 0..cols {
                acc += w[r * cols + c] * x[c];
            }
            y[r] = acc;
        }
        y
    }

    fn cpu_qk_norm_rope(
        buf: &mut [f32],
        gamma: &[f32],
        count: usize,
        n_heads: usize,
        hd: usize,
        base_pos: usize,
        eps: f32,
        theta: f32,
    ) {
        let half = hd / 2;
        for t in 0..count {
            let pos = (base_pos + t) as f32;
            for h in 0..n_heads {
                let off = (t * n_heads + h) * hd;
                let norm = cpu_rms_norm(&buf[off..off + hd], gamma, eps);
                for d in 0..half {
                    let ang = pos * theta.powf(-2.0 * (d as f32) / (hd as f32));
                    let (s, c) = ang.sin_cos();
                    let a = norm[d];
                    let b = norm[half + d];
                    buf[off + d] = a * c - b * s;
                    buf[off + half + d] = b * c + a * s;
                }
            }
        }
    }

    #[test]
    fn dspark_end_to_end_matches_cpu_oracle() {
        let gpu = Linear::new().expect("Metal Linear");
        let h = 64usize;
        let num_layers = 2usize;
        let nq = 4usize;
        let nk = 2usize;
        let hd = 32usize;
        let inter = 128usize;
        let block_size = 4usize;
        let gamma = block_size - 1;
        let rank = 16usize;
        let vocab = 128usize;
        let unpadded = 120usize;
        let n_taps = 4usize;
        let eps = 1e-6f32;
        let theta = 10_000.0f32;
        let softcap = 30.0f32;

        let mut local_layers = HashSet::new();
        local_layers.insert(0);
        let cfg = DsparkConfig {
            hidden: h,
            num_layers,
            nq,
            nk,
            head_dim: hd,
            inter,
            eps,
            rope_theta: theta,
            local_layers,
            sliding_window: 16,
            block_size,
            gamma,
            markov_rank: rank,
            target_layer_ids: vec![0, 1, 2, 3],
            vocab,
            unpadded_vocab: unpadded,
            final_logit_softcap: softcap,
            mup_mult: 0.0,
        };

        // Synthetic weights
        let mut raw_f32: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
        let mut insert = |k: &str, shape: Vec<usize>, seed: u64, sc: f32| {
            let n: usize = shape.iter().product();
            raw_f32.insert(k.to_owned(), (shape, det_vec(n, seed, sc)));
        };
        insert("fuse_weight", vec![num_layers + 1, n_taps], 1, 0.5);
        insert("mask_embed", vec![h], 2, 0.2);
        insert("norm.weight", vec![h], 3, 1.0);
        for i in 0..num_layers {
            let s = 100 + i as u64 * 50;
            insert(&format!("layers.{i}.dflare_norm.weight"), vec![h], s + 1, 0.8);
            insert(&format!("layers.{i}.input_layernorm.weight"), vec![h], s + 2, 0.8);
            insert(&format!("layers.{i}.post_attention_layernorm.weight"), vec![h], s + 3, 0.8);
            insert(&format!("layers.{i}.self_attn.q_norm.weight"), vec![hd], s + 4, 0.8);
            insert(&format!("layers.{i}.self_attn.k_norm.weight"), vec![hd], s + 5, 0.8);
            insert(&format!("layers.{i}.self_attn.k_norm_ctx.weight"), vec![hd], s + 6, 0.8);
            insert(&format!("layers.{i}.self_attn.q_proj.weight"), vec![nq * hd, h], s + 7, 0.15);
            insert(&format!("layers.{i}.self_attn.k_proj.weight"), vec![nk * hd, h], s + 8, 0.15);
            insert(&format!("layers.{i}.self_attn.v_proj.weight"), vec![nk * hd, h], s + 9, 0.15);
            insert(&format!("layers.{i}.self_attn.o_proj.weight"), vec![h, nq * hd], s + 10, 0.15);
            insert(&format!("layers.{i}.self_attn.k_proj_ctx.weight"), vec![nk * hd, h], s + 11, 0.15);
            insert(&format!("layers.{i}.self_attn.v_proj_ctx.weight"), vec![nk * hd, h], s + 12, 0.15);
            insert(&format!("layers.{i}.mlp.gate_proj.weight"), vec![inter, h], s + 13, 0.15);
            insert(&format!("layers.{i}.mlp.up_proj.weight"), vec![inter, h], s + 14, 0.15);
            insert(&format!("layers.{i}.mlp.down_proj.weight"), vec![h, inter], s + 15, 0.15);
        }
        insert("markov_head.dflare_norm.weight", vec![h], 501, 0.8);
        insert("markov_head.markov_w1.weight", vec![vocab, rank], 502, 0.3);
        insert("markov_head.rnn_proj.weight", vec![3 * rank, 2 * rank + 2 * h], 503, 0.2);
        insert("markov_head.rnn_proj.bias", vec![3 * rank], 504, 0.1);
        insert("markov_head.hidden_out.weight", vec![h, rank], 505, 0.3);
        insert("markov_head.hidden_out.bias", vec![h], 506, 0.1);

        let raw_bytes: HashMap<String, (Vec<usize>, Vec<u8>)> = raw_f32
            .iter()
            .map(|(k, (sh, v))| (k.clone(), (sh.clone(), f32_to_bf16_bytes(v))))
            .collect();
        let views: Vec<(&str, TensorView<'_>)> = raw_bytes
            .iter()
            .map(|(k, (sh, b))| {
                (
                    k.as_str(),
                    TensorView::new(Dtype::BF16, sh.clone(), b.as_slice()).unwrap(),
                )
            })
            .collect();
        let st_bytes = serialize(views, None).expect("serialize mtp");

        // Target lm_head & embed_norm
        let lm_w = det_vec(vocab * h, 900, 0.5);
        let lm_qm = QuantMatrix::from_f32(QuantFormat::Bf16, vocab, h, &lm_w).unwrap();
        let lm_packed = gpu
            .upload_quant_packed(lm_qm.as_bytes(), QuantFormat::Bf16, 1.0)
            .unwrap();
        let lm_head = NativeProjection::from_quant_packed(&lm_packed, vocab, h).unwrap();
        let embed_norm_vals = det_vec(h, 901, 0.9);
        let embed_norm_buf = upload_f32(&gpu, &embed_norm_vals).unwrap();

        let model = Rc::new(
            DsparkModel::from_bytes_for_test(cfg.clone(), &gpu, lm_head, QuantFormat::Bf16, &st_bytes)
                .expect("DsparkModel load"),
        );
        let mut session = DsparkSession::new(Rc::clone(&model), &gpu, false).unwrap();

        // Ingest 5 context tokens (with tap_stride_rows = 6 to test non-packed verify stride!)
        let ctx_len = 5usize;
        let tap_stride = 6usize;
        let taps_vals = det_vec(n_taps * tap_stride * h, 902, 0.4);
        let taps_buf = upload_f32(&gpu, &taps_vals).unwrap();
        let anchor_tok = 7u32;
        let anchor_emb = det_vec(h, 903, 0.5);

        session.prepare_ingest(&gpu, 0, ctx_len).unwrap();
        let mut tape = OpsTape::default();
        session.encode_ingest(&mut tape, taps_buf.as_buf(), 0, ctx_len, tap_stride, true);
        session.encode_propose(
            &mut tape,
            embed_norm_buf.as_buf(),
            lm_head,
            anchor_tok,
            &anchor_emb,
            gamma,
        );
        tape.execute(&gpu, &[]).expect("dspark execute");
        let gpu_drafts = session.read_drafts(gamma);

        // ---- Exact FP32 CPU Oracle ----
        let get = |k: &str| -> &[f32] { &raw_f32[k].1 };
        let fw = get("fuse_weight");
        let mut alphas = Vec::new();
        for r in 0..=num_layers {
            let sl = &fw[r * n_taps..(r + 1) * n_taps];
            let mx = sl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let ex: Vec<f32> = sl.iter().map(|&v| (v - mx).exp()).collect();
            let s: f32 = ex.iter().sum();
            alphas.push(ex.into_iter().map(|v| v / s).collect::<Vec<_>>());
        }
        let mix_row = |row: usize, t: usize, gamma_w: &[f32]| -> Vec<f32> {
            let mut acc = vec![0.0f32; h];
            for k in 0..n_taps {
                let a = alphas[row][k];
                let off = (k * tap_stride + t) * h;
                for d in 0..h {
                    acc[d] += a * taps_vals[off + d];
                }
            }
            cpu_rms_norm(&acc, gamma_w, eps)
        };

        let f_rnn_cpu = mix_row(num_layers, ctx_len - 1, get("markov_head.dflare_norm.weight"));
        let mut k_caches = vec![vec![0.0f32; (ctx_len + block_size) * nk * hd]; num_layers];
        let mut v_caches = vec![vec![0.0f32; (ctx_len + block_size) * nk * hd]; num_layers];
        for i in 0..num_layers {
            let mut k_ctx = vec![0.0f32; ctx_len * nk * hd];
            for t in 0..ctx_len {
                let ctx_h = mix_row(i, t, get(&format!("layers.{i}.dflare_norm.weight")));
                let kv_k = cpu_matvec(get(&format!("layers.{i}.self_attn.k_proj_ctx.weight")), nk * hd, h, &ctx_h);
                let kv_v = cpu_matvec(get(&format!("layers.{i}.self_attn.v_proj_ctx.weight")), nk * hd, h, &ctx_h);
                k_ctx[t * nk * hd..(t + 1) * nk * hd].copy_from_slice(&kv_k);
                v_caches[i][t * nk * hd..(t + 1) * nk * hd].copy_from_slice(&kv_v);
            }
            cpu_qk_norm_rope(
                &mut k_ctx,
                get(&format!("layers.{i}.self_attn.k_norm_ctx.weight")),
                ctx_len,
                nk,
                hd,
                0,
                eps,
                theta,
            );
            k_caches[i][..ctx_len * nk * hd].copy_from_slice(&k_ctx);
        }

        // Draft forward
        let mut x = vec![0.0f32; block_size * h];
        x[..h].copy_from_slice(&cpu_rms_norm(&anchor_emb, &embed_norm_vals, eps));
        for t in 1..block_size {
            x[t * h..(t + 1) * h].copy_from_slice(get("mask_embed"));
        }
        let total_k = ctx_len + block_size;
        for i in 0..num_layers {
            let mut q = vec![0.0f32; block_size * nq * hd];
            let mut k = vec![0.0f32; block_size * nk * hd];
            let mut v = vec![0.0f32; block_size * nk * hd];
            for t in 0..block_size {
                let xn = cpu_rms_norm(&x[t * h..(t + 1) * h], get(&format!("layers.{i}.input_layernorm.weight")), eps);
                q[t * nq * hd..(t + 1) * nq * hd].copy_from_slice(&cpu_matvec(get(&format!("layers.{i}.self_attn.q_proj.weight")), nq * hd, h, &xn));
                k[t * nk * hd..(t + 1) * nk * hd].copy_from_slice(&cpu_matvec(get(&format!("layers.{i}.self_attn.k_proj.weight")), nk * hd, h, &xn));
                v[t * nk * hd..(t + 1) * nk * hd].copy_from_slice(&cpu_matvec(get(&format!("layers.{i}.self_attn.v_proj.weight")), nk * hd, h, &xn));
            }
            cpu_qk_norm_rope(&mut q, get(&format!("layers.{i}.self_attn.q_norm.weight")), block_size, nq, hd, ctx_len, eps, theta);
            cpu_qk_norm_rope(&mut k, get(&format!("layers.{i}.self_attn.k_norm.weight")), block_size, nk, hd, ctx_len, eps, theta);
            k_caches[i][ctx_len * nk * hd..total_k * nk * hd].copy_from_slice(&k);
            v_caches[i][ctx_len * nk * hd..total_k * nk * hd].copy_from_slice(&v);

            let scale = (hd as f32).sqrt().recip();
            let gqa = nq / nk;
            let mut attn_o = vec![0.0f32; block_size * nq * hd];
            for t in 0..block_size {
                for qh in 0..nq {
                    let kh = qh / gqa;
                    let qv = &q[(t * nq + qh) * hd..(t * nq + qh + 1) * hd];
                    let mut scores = Vec::with_capacity(total_k);
                    let mut mx = f32::NEG_INFINITY;
                    for kp in 0..total_k {
                        let kv = &k_caches[i][(kp * nk + kh) * hd..(kp * nk + kh + 1) * hd];
                        let s: f32 = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * scale;
                        mx = mx.max(s);
                        scores.push(s);
                    }
                    let ex: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
                    let denom: f32 = ex.iter().sum();
                    let dst = &mut attn_o[(t * nq + qh) * hd..(t * nq + qh + 1) * hd];
                    for (kp, &w) in ex.iter().enumerate() {
                        let vv = &v_caches[i][(kp * nk + kh) * hd..(kp * nk + kh + 1) * hd];
                        let p = w / denom;
                        for d in 0..hd {
                            dst[d] += p * vv[d];
                        }
                    }
                }
            }
            for t in 0..block_size {
                let o = cpu_matvec(get(&format!("layers.{i}.self_attn.o_proj.weight")), h, nq * hd, &attn_o[t * nq * hd..(t + 1) * nq * hd]);
                for d in 0..h {
                    x[t * h + d] += o[d];
                }
                let mn = cpu_rms_norm(&x[t * h..(t + 1) * h], get(&format!("layers.{i}.post_attention_layernorm.weight")), eps);
                let g = cpu_matvec(get(&format!("layers.{i}.mlp.gate_proj.weight")), inter, h, &mn);
                let u = cpu_matvec(get(&format!("layers.{i}.mlp.up_proj.weight")), inter, h, &mn);
                let sw: Vec<f32> = g.iter().zip(&u).map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv).collect();
                let mo = cpu_matvec(get(&format!("layers.{i}.mlp.down_proj.weight")), h, inter, &sw);
                for d in 0..h {
                    x[t * h + d] += mo[d];
                }
            }
        }
        let mut draft_h_cpu = vec![0.0f32; block_size * h];
        for t in 0..block_size {
            draft_h_cpu[t * h..(t + 1) * h].copy_from_slice(&cpu_rms_norm(&x[t * h..(t + 1) * h], get("norm.weight"), eps));
        }

        // Markov steps CPU oracle
        let mut state = vec![0.0f32; rank];
        let mut prev_tok = anchor_tok as usize;
        let mut cpu_drafts = Vec::with_capacity(gamma);
        let w1 = get("markov_head.markov_w1.weight");
        let rnn_w = get("markov_head.rnn_proj.weight");
        let rnn_b = get("markov_head.rnn_proj.bias");
        let ho_w = get("markov_head.hidden_out.weight");
        let ho_b = get("markov_head.hidden_out.bias");
        for step in 0..gamma {
            let dh = &draft_h_cpu[(step + 1) * h..(step + 2) * h];
            let mut z = Vec::with_capacity(2 * rank + 2 * h);
            z.extend_from_slice(&state);
            z.extend_from_slice(&w1[prev_tok * rank..(prev_tok + 1) * rank]);
            z.extend_from_slice(dh);
            z.extend_from_slice(&f_rnn_cpu);
            let mut proj = cpu_matvec(rnn_w, 3 * rank, z.len(), &z);
            for j in 0..3 * rank {
                proj[j] += rnn_b[j];
            }
            let mut latent = vec![0.0f32; rank];
            for r in 0..rank {
                let g = 1.0 / (1.0 + (-proj[r]).exp());
                state[r] = g * state[r] + (1.0 - g) * proj[rank + r].tanh();
                latent[r] = proj[2 * rank + r].tanh();
            }
            let delta = cpu_matvec(ho_w, h, rank, &latent);
            let mut combined = vec![0.0f32; h];
            for d in 0..h {
                combined[d] = dh[d] + delta[d] + ho_b[d];
            }
            let logits = cpu_matvec(&lm_w, unpadded, h, &combined);
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0usize;
            for (v, &lv) in logits.iter().enumerate() {
                let sc = (lv / softcap).tanh() * softcap;
                if sc > best_v {
                    best_v = sc;
                    best_i = v;
                }
            }
            cpu_drafts.push(best_i as u32);
            prev_tok = best_i;
        }

        assert_eq!(
            gpu_drafts, cpu_drafts,
            "DSpark GPU drafts {gpu_drafts:?} != CPU oracle {cpu_drafts:?}"
        );
    }
}
