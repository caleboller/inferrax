//! Modular Inkling-2 & Inkling-2-Mini decoder built on the shared `crate::ops` Metal primitives.
//!
//! Supports both looped (`inkling2_loop` / `inkling2_loop_text`, e.g. Inkling-2-Mini) and
//! unlooped (`inkling2` / `inkling2_text`, e.g. Inkling-2-Small) architectures, mixed per-layer
//! NVFP4 / MXFP8 / affine 4-bit routed MoE experts with bounded SLRU residency (`0 B` swap),
//! FP16 and INT8 KV caches, sliding-window + global banded-relative-bias attention with
//! query-dependent sinks, static/dynamic k=4 short convolutions, Block AttentionResidual,
//! loop message controllers, and prefix-cache snapshots / live cloning.

use crate::checkpoint::{Checkpoint, KvCacheMode};
use crate::dspark::DsparkSession;
use crate::linear::{Linear, NativeProjection};
use crate::ops::{
    build_moe_buckets, OpsAttnParams, OpsBuf, OpsBuffer, OpsMoeBucket, OpsMoeParams,
    OpsMoePlanePtr, OpsRouteParams, OpsTape,
};
use crate::quant::QuantFormat;
use serde_json::Value;
use std::collections::HashSet;
use std::ffi::c_void;
use std::rc::Rc;

const PREFILL_CHUNK: usize = 1024;
const SPLIT_K_PARTS: u32 = 32;

#[derive(Clone, Debug)]
struct LoopConfig {
    core_start: usize,
    core_end: usize,
    num_passes: usize,
    gate_rank: usize,
}

#[derive(Clone, Debug)]
struct Inkling2Config {
    hidden: usize,
    num_layers: usize,
    vocab: usize,
    unpadded_vocab: usize,
    final_logit_softcap: f32,
    eps: f32,
    use_value_norm: bool,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    swa_n_heads: usize,
    swa_n_kv: usize,
    swa_head_dim: usize,
    sliding_window: usize,
    d_rel: usize,
    rel_extent: usize,
    local_layers: HashSet<usize>,
    log_scaling_floor: f32,
    log_scaling_alpha: f32,
    qk_l2_clip: f32,
    rel_l2_clip: f32,
    _sconv_k: usize,
    layers_per_block: usize,
    attn_res_norm_values: bool,
    n_experts: usize,
    top_k: usize,
    inter: usize,
    gate_softcap: f32,
    up_softcap: f32,
    route_scale: f32,
    use_gate_bias: bool,
    max_pos: usize,
    loop_cfg: Option<LoopConfig>,
    layer_indices: Vec<usize>,
}

impl Inkling2Config {
    fn from_checkpoint(c: &Checkpoint) -> Result<Self, String> {
        let t = c.text();
        let req_usize = |k: &str| -> Result<usize, String> {
            t.get(k)
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .ok_or_else(|| format!("inkling2 config missing {k}"))
        };
        let opt_usize = |k: &str, d: usize| -> usize {
            t.get(k).and_then(Value::as_u64).map_or(d, |v| v as usize)
        };
        let opt_f32 = |k: &str, d: f32| -> f32 {
            t.get(k).and_then(Value::as_f64).map_or(d, |v| v as f32)
        };
        let opt_bool = |k: &str, d: bool| -> bool {
            t.get(k).and_then(Value::as_bool).unwrap_or(d)
        };

        let hidden = req_usize("hidden_size")?;
        let num_layers = req_usize("num_hidden_layers")?;
        let vocab = req_usize("vocab_size")?;
        let unpadded_vocab = opt_usize("unpadded_vocab_size", vocab).min(vocab);
        let n_heads = req_usize("num_attention_heads")?;
        let n_kv = req_usize("num_key_value_heads")?;
        let head_dim = opt_usize("head_dim", hidden / n_heads.max(1));
        let swa_n_heads = opt_usize("swa_num_attention_heads", n_heads);
        let swa_n_kv = opt_usize("swa_num_key_value_heads", n_kv);
        let swa_head_dim = opt_usize("swa_head_dim", head_dim);
        let sconv_k = opt_usize("sconv_kernel_size", 4);
        if sconv_k != 4 {
            return Err(format!("inkling2 requires sconv_kernel_size == 4, got {sconv_k}"));
        }

        let mut local_layers = HashSet::new();
        if let Some(arr) = t.get("local_layer_ids").and_then(Value::as_array) {
            for v in arr {
                if let Some(id) = v.as_u64() {
                    local_layers.insert(id as usize);
                }
            }
        }
        let loop_cfg = if let Some(lc) = t.get("loop_config").filter(|v| v.is_object()) {
            let core_start = lc.get("core_start").and_then(Value::as_u64).unwrap_or(0) as usize;
            let core_end = lc.get("core_end").and_then(Value::as_u64).unwrap_or(0) as usize;
            let num_passes = lc.get("num_passes").and_then(Value::as_u64).unwrap_or(1) as usize;
            let gate_rank = lc.get("gate_rank").and_then(Value::as_u64).unwrap_or(64) as usize;
            if core_end > core_start && core_end <= num_layers && num_passes >= 1 {
                Some(LoopConfig { core_start, core_end, num_passes, gate_rank })
            } else {
                None
            }
        } else {
            None
        };

        let mut layer_indices = Vec::new();
        if let Some(lc) = &loop_cfg {
            layer_indices.extend(0..lc.core_start);
            for _ in 0..lc.num_passes {
                layer_indices.extend(lc.core_start..lc.core_end);
            }
            layer_indices.extend(lc.core_end..num_layers);
        } else {
            layer_indices.extend(0..num_layers);
        }

        let log_scaling_floor = t
            .get("log_scaling_n_floor")
            .and_then(Value::as_f64)
            .map_or(0.0, |v| v as f32);

        Ok(Self {
            hidden,
            num_layers,
            vocab,
            unpadded_vocab,
            final_logit_softcap: opt_f32("final_logit_softcapping", 0.0),
            eps: opt_f32("rms_norm_eps", 1e-6),
            use_value_norm: opt_bool("use_value_norm_no_gamma", true),
            n_heads,
            n_kv,
            head_dim,
            swa_n_heads,
            swa_n_kv,
            swa_head_dim,
            sliding_window: opt_usize("sliding_window_size", 1024),
            d_rel: opt_usize("d_rel", 16),
            rel_extent: opt_usize("rel_extent", 1024),
            local_layers,
            log_scaling_floor,
            log_scaling_alpha: opt_f32("log_scaling_alpha", 0.1),
            qk_l2_clip: opt_f32("qk_l2_clip_threshold", 22.627_417),
            rel_l2_clip: opt_f32("rel_l2_clip_threshold", 8.0),
            _sconv_k: sconv_k,
            layers_per_block: opt_usize("n_layers_per_attn_res_block", 6).max(1),
            attn_res_norm_values: opt_bool("attn_res_normalize_values", true),
            n_experts: req_usize("n_routed_experts")?,
            top_k: opt_usize("num_experts_per_tok", 8),
            inter: req_usize("intermediate_size")?,
            gate_softcap: opt_f32("mlp_gate_softcap", 4.0),
            up_softcap: opt_f32("mlp_up_softcap", 25.0),
            route_scale: opt_f32("route_scale", 8.0),
            use_gate_bias: opt_bool("use_gate_bias", true),
            max_pos: opt_usize("model_max_length", opt_usize("max_position_embeddings", 131_072)),
            loop_cfg,
            layer_indices,
        })
    }

    fn is_sliding(&self, layer_idx: usize) -> bool {
        self.local_layers.contains(&layer_idx)
    }

    fn layer_heads(&self, layer_idx: usize) -> (usize, usize, usize) {
        if self.is_sliding(layer_idx) {
            (self.swa_n_heads, self.swa_n_kv, self.swa_head_dim)
        } else {
            (self.n_heads, self.n_kv, self.head_dim)
        }
    }
}

struct ControllerWeights {
    down: NativeProjection,
    forget: NativeProjection,
    gain: NativeProjection,
}

enum KvConvWeights {
    Static { k_w: OpsBuffer, v_w: OpsBuffer },
    Dynamic {
        k_static: OpsBuffer,
        k_proj: NativeProjection,
        v_static: OpsBuffer,
        v_proj: NativeProjection,
    },
}

struct LocalExpertFallback {
    _bufs: Vec<OpsBuffer>,
    slabs: Vec<*mut c_void>,
    planes: Vec<OpsMoePlanePtr>,
}

struct LayerWeights {
    is_sliding: bool,
    is_block_boundary: bool,
    nq: usize,
    nk: usize,
    hd: usize,
    sliding: usize,
    rel_extent: usize,
    attn_res_q: Option<OpsBuffer>,
    mlp_res_q: OpsBuffer,
    input_norm: Option<OpsBuffer>,
    q_norm: Option<OpsBuffer>,
    k_norm: Option<OpsBuffer>,
    v_norm: Option<OpsBuffer>,
    post_attn_norm: OpsBuffer,
    q_proj: NativeProjection,
    k_proj: NativeProjection,
    v_proj: NativeProjection,
    r_proj: NativeProjection,
    o_proj: NativeProjection,
    gate_proj: NativeProjection,
    sink_proj: NativeProjection,
    q_scale: OpsBuffer,
    rel_scale: OpsBuffer,
    rel_proj: OpsBuffer,
    kv_conv: KvConvWeights,
    attn_sconv_w: OpsBuffer,
    mlp_sconv_w: OpsBuffer,
    router_proj: NativeProjection,
    router_bias: Option<OpsBuffer>,
    controllers: Option<[ControllerWeights; 4]>, // attn, k, v, mlp
    switch_names: [String; 3],
    moe_fmt: u32, // 0=NVFP4, 1=MXFP8, 2=Affine4g64
    plane_bytes: [u32; 3],
    scales2: [Vec<f32>; 3],
    local_experts: Option<LocalExpertFallback>,
    fast_decode_attn: bool,
    fast_decode_o_proj: bool,
    fast_decode_ctrl: bool,
    fast_decode_router: bool,
}

struct VisitCache {
    is_sliding: bool,
    nk: usize,
    hd: usize,
    kv_int8: bool,
    kv_cap: usize,
    k_cache: OpsBuffer,
    v_cache: OpsBuffer,
    k_scales: Option<OpsBuffer>,
    v_scales: Option<OpsBuffer>,
    convs: [OpsBuffer; 4], // k_sconv, v_sconv, attn_sconv, mlp_sconv
}

impl VisitCache {
    fn new(gpu: &Linear, hidden: usize, nk: usize, hd: usize, sliding: usize, kv_int8: bool) -> Result<Self, String> {
        let is_sliding = sliding > 0;
        // Power-of-2 ring capacity >= sliding + PREFILL_CHUNK so Metal uses 1-cycle bitmask
        // instead of 32-bit integer modulo on every KV token AND a prefill chunk never wraps onto itself!
        let kv_cap = if is_sliding { (sliding + PREFILL_CHUNK).next_power_of_two() } else { 256 };
        let elem_bytes = if kv_int8 { 1 } else { 2 };
        let kv_bytes = kv_cap * nk * hd * elem_bytes;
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
        let kv_conv_bytes = 3 * nk * hd * 4;
        let h_conv_bytes = 3 * hidden * 4;
        let c0 = OpsBuffer::new(gpu, kv_conv_bytes, false)?;
        let c1 = OpsBuffer::new(gpu, kv_conv_bytes, false)?;
        let c2 = OpsBuffer::new(gpu, h_conv_bytes, false)?;
        let c3 = OpsBuffer::new(gpu, h_conv_bytes, false)?;
        Ok(Self {
            is_sliding,
            nk,
            hd,
            kv_int8,
            kv_cap,
            k_cache,
            v_cache,
            k_scales,
            v_scales,
            convs: [c0, c1, c2, c3],
        })
    }

    fn ensure_cap(&mut self, gpu: &Linear, need_pos: usize, used_pos: usize) -> Result<(), String> {
        if self.is_sliding || need_pos <= self.kv_cap {
            return Ok(());
        }
        let mut new_cap = self.kv_cap.max(256);
        while new_cap < need_pos {
            new_cap *= 2;
        }
        let elem_bytes = if self.kv_int8 { 1 } else { 2 };
        let new_k = OpsBuffer::new(gpu, new_cap * self.nk * self.hd * elem_bytes, false)?;
        let new_v = OpsBuffer::new(gpu, new_cap * self.nk * self.hd * elem_bytes, false)?;
        let mut tape = OpsTape::default();
        let copy_kv = used_pos * self.nk * self.hd * elem_bytes;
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
        for c in &self.convs {
            out.push(c.raw());
        }
    }
}

struct Scratch {
    cap: usize,
    x_cur: OpsBuffer,
    x_norm: [OpsBuffer; 3],
    x_h: OpsBuffer,
    x_sum: OpsBuffer,
    mixed: OpsBuffer,
    q_in: OpsBuffer,
    k_in: OpsBuffer,
    v_in: OpsBuffer,
    attn_q: OpsBuffer,
    attn_k: OpsBuffer,
    attn_v: OpsBuffer,
    attn_k_conv: OpsBuffer,
    attn_v_conv: OpsBuffer,
    attn_r: OpsBuffer,
    attn_gate: OpsBuffer,
    attn_sink: OpsBuffer,
    attn_out: OpsBuffer,
    attn_proj_out: OpsBuffer,
    dyn_kw: OpsBuffer,
    dyn_vw: OpsBuffer,
    part_ml: OpsBuffer,
    part_o: OpsBuffer,
    resid: OpsBuffer,
    mlp_in: OpsBuffer,
    mlp_out: OpsBuffer,
    blocks: OpsBuffer,
    prelude_x: OpsBuffer,
    bank: OpsBuffer,
    messages: OpsBuffer,
    msg_pair: [OpsBuffer; 3],
    msg_hid: [OpsBuffer; 3],
    msg_forget: [OpsBuffer; 3],
    msg_gain: [OpsBuffer; 3],
    norm_sq: [OpsBuffer; 3],
    route_logits: OpsBuffer,
    top_ids: OpsBuffer,
    top_wts: OpsBuffer,
    moe_x_h: OpsBuffer,
    moe_mid: OpsBuffer,
    moe_slot_out: OpsBuffer,
    moe_sorted: OpsBuffer,
    moe_buckets: OpsBuffer,
    moe_bucket_meta: OpsBuffer,
    moe_planes: Vec<OpsBuffer>,
    logits: OpsBuffer,
    win_ids: OpsBuffer,
    win_vals: OpsBuffer,
}

impl Scratch {
    fn new(gpu: &Linear, cfg: &Inkling2Config, cap: usize) -> Result<Self, String> {
        let h = cfg.hidden;
        let max_nq = cfg.n_heads.max(cfg.swa_n_heads);
        let max_nk = cfg.n_kv.max(cfg.swa_n_kv);
        let max_hd = cfg.head_dim.max(cfg.swa_head_dim);
        let q_dim = max_nq * max_hd;
        let kv_dim = max_nk * max_hd;
        let max_blocks = (cfg.num_layers / cfg.layers_per_block + 4).max(8);
        let rank = cfg.loop_cfg.as_ref().map_or(64, |lc| lc.gate_rank);
        let max_dim = q_dim.max(h).max(2 * h);
        let n_tiles = (cfg.unpadded_vocab + 511) / 512;

        let mut moe_planes = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            moe_planes.push(OpsBuffer::new(
                gpu,
                cfg.n_experts * std::mem::size_of::<OpsMoePlanePtr>(),
                true,
            )?);
        }

        Ok(Self {
            cap,
            x_cur: OpsBuffer::new(gpu, cap * h * 4, true)?,
            x_norm: [
                OpsBuffer::new(gpu, cap * h * 4, false)?,
                OpsBuffer::new(gpu, cap * h * 4, false)?,
                OpsBuffer::new(gpu, cap * h * 4, false)?,
            ],
            x_h: OpsBuffer::new(gpu, cap.max(24) * max_dim * 2, false)?,
            x_sum: OpsBuffer::new(gpu, cap.max(24) * (max_dim / 64).max(1) * 4, false)?,
            mixed: OpsBuffer::new(gpu, 3 * cap * h * 4, false)?,
            q_in: OpsBuffer::new(gpu, cap * h * 4, false)?,
            k_in: OpsBuffer::new(gpu, cap * h * 4, false)?,
            v_in: OpsBuffer::new(gpu, cap * h * 4, false)?,
            attn_q: OpsBuffer::new(gpu, cap * q_dim * 4, false)?,
            attn_k: OpsBuffer::new(gpu, cap * kv_dim * 4, false)?,
            attn_v: OpsBuffer::new(gpu, cap * kv_dim * 4, false)?,
            attn_k_conv: OpsBuffer::new(gpu, cap * kv_dim * 4, false)?,
            attn_v_conv: OpsBuffer::new(gpu, cap * kv_dim * 4, false)?,
            attn_r: OpsBuffer::new(gpu, cap * max_nq * cfg.d_rel.max(1) * 4, false)?,
            attn_gate: OpsBuffer::new(gpu, cap * q_dim * 4, false)?,
            attn_sink: OpsBuffer::new(gpu, cap * max_nq * 4, false)?,
            attn_out: OpsBuffer::new(gpu, cap * q_dim * 4, false)?,
            attn_proj_out: OpsBuffer::new(gpu, cap * h * 4, false)?,
            dyn_kw: OpsBuffer::new(gpu, cap * max_nk * 4 * 4, false)?,
            dyn_vw: OpsBuffer::new(gpu, cap * max_nk * 4 * 4, false)?,
            part_ml: OpsBuffer::new(gpu, 8 * max_nq * (SPLIT_K_PARTS as usize) * 8, false)?,
            part_o: OpsBuffer::new(gpu, 8 * max_nq * (SPLIT_K_PARTS as usize) * max_hd * 4, false)?,
            resid: OpsBuffer::new(gpu, cap * h * 4, false)?,
            mlp_in: OpsBuffer::new(gpu, cap * h * 4, false)?,
            mlp_out: OpsBuffer::new(gpu, cap * h * 4, false)?,
            blocks: OpsBuffer::new(gpu, max_blocks * cap * h * 4, false)?,
            prelude_x: OpsBuffer::new(gpu, cap * h * 4, false)?,
            bank: OpsBuffer::new(gpu, max_blocks * cap * h * 4, false)?,
            messages: OpsBuffer::new(gpu, 4 * cap * h * 4, false)?,
            msg_pair: [
                OpsBuffer::new(gpu, cap * 2 * h * 4, false)?,
                OpsBuffer::new(gpu, cap * 2 * h * 4, false)?,
                OpsBuffer::new(gpu, cap * 2 * h * 4, false)?,
            ],
            msg_hid: [
                OpsBuffer::new(gpu, cap * rank * 4, false)?,
                OpsBuffer::new(gpu, cap * rank * 4, false)?,
                OpsBuffer::new(gpu, cap * rank * 4, false)?,
            ],
            msg_forget: [
                OpsBuffer::new(gpu, cap * h * 4, false)?,
                OpsBuffer::new(gpu, cap * h * 4, false)?,
                OpsBuffer::new(gpu, cap * h * 4, false)?,
            ],
            msg_gain: [
                OpsBuffer::new(gpu, cap * h * 4, false)?,
                OpsBuffer::new(gpu, cap * h * 4, false)?,
                OpsBuffer::new(gpu, cap * h * 4, false)?,
            ],
            norm_sq: [
                OpsBuffer::new(gpu, 256, false)?,
                OpsBuffer::new(gpu, 256, false)?,
                OpsBuffer::new(gpu, 256, false)?,
            ],
            route_logits: OpsBuffer::new(gpu, cap * cfg.n_experts * 4, false)?,
            top_ids: OpsBuffer::new(gpu, cap * cfg.top_k * 4, true)?,
            top_wts: OpsBuffer::new(gpu, cap * cfg.top_k * 4, true)?,
            moe_x_h: OpsBuffer::new(gpu, 8 * h * 2, false)?,
            moe_mid: OpsBuffer::new(gpu, cap * cfg.top_k * cfg.inter * 2, false)?,
            moe_slot_out: OpsBuffer::new(
                gpu,
                (cap * cfg.top_k * h * 2).max(8 * cfg.top_k * h * 4),
                false,
            )?,
            moe_sorted: OpsBuffer::new(gpu, cap * cfg.top_k * 8, true)?,
            moe_buckets: OpsBuffer::new(
                gpu,
                (cap * cfg.top_k).max(1) * std::mem::size_of::<OpsMoeBucket>(),
                true,
            )?,
            moe_bucket_meta: OpsBuffer::new(gpu, 16, false)?,
            moe_planes,
            logits: OpsBuffer::new(gpu, cfg.vocab * 4, true)?,
            win_ids: OpsBuffer::new(gpu, 8 * n_tiles * 4, true)?,
            win_vals: OpsBuffer::new(gpu, 8 * n_tiles * 4, true)?,
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct PendingMtpCommit {
    base_pos: usize,
    verify_count: usize,
    keep: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChunkMode {
    Advance,
    EmitLast { need_logits: bool },
    VerifyAll,
}

pub(crate) struct Inkling2PromptSnap {
    pub(crate) pos: usize,
    kv_caps: Vec<usize>,
    dspark_ctx_pos: Option<usize>,
    dspark_kv_caps: Vec<usize>,
    bufs: crate::linear::BufferSnapshot,
}

pub(crate) struct Inkling2 {
    cfg: Inkling2Config,
    kv_int8: bool,
    limit: usize,
    has_mtp: bool,
    mtp_active: bool,
    embed_name: String,
    embed_norm: OpsBuffer,
    final_res_q: OpsBuffer,
    final_norm: OpsBuffer,
    lm_head: NativeProjection,
    message_queries: Vec<OpsBuffer>,
    layers: Vec<LayerWeights>,
    visits: Vec<VisitCache>,
    scratch: Scratch,
    dspark: Option<DsparkSession>,
    pending_mtp_commit: Option<PendingMtpCommit>,
    taps: Option<OpsBuffer>,
    conv_hist: Vec<[OpsBuffer; 4]>,
    tape: OpsTape,
    emb_scratch: Vec<f32>,
    sorted_scratch: Vec<u32>,
    buckets_scratch: Vec<OpsMoeBucket>,
    cached_resident_key: Option<(usize, usize, usize)>,
    cached_resident_slabs: Vec<*mut c_void>,
}

fn upload_f32_tensor(c: &Checkpoint, gpu: &Linear, name: &str) -> Result<OpsBuffer, String> {
    let vals = c.values(name)?;
    let mut buf = OpsBuffer::new(gpu, vals.len() * 4, true)?;
    buf.as_mut_slice::<f32>(vals.len()).copy_from_slice(&vals);
    Ok(buf)
}

fn upload_f32_slice(gpu: &Linear, vals: &[f32]) -> Result<OpsBuffer, String> {
    let mut buf = OpsBuffer::new(gpu, vals.len() * 4, true)?;
    buf.as_mut_slice::<f32>(vals.len()).copy_from_slice(vals);
    Ok(buf)
}

fn resolve_prefixes(c: &Checkpoint) -> (String, String) {
    let model_prefix = if c.has("language_model.model.embed_tokens.weight") {
        "language_model.model"
    } else if c.has("model.language_model.embed_tokens.weight") {
        "model.language_model"
    } else {
        "model"
    };
    let head = if c.has("language_model.lm_head.weight") {
        "language_model.lm_head"
    } else if c.has("lm_head.weight") {
        "lm_head"
    } else {
        "language_model.model.embed_tokens"
    };
    (model_prefix.to_owned(), head.to_owned())
}

fn build_local_expert_fallback(
    c: &Checkpoint,
    gpu: &Linear,
    switch_names: &[String; 3],
    n_experts: usize,
    scales2: &[Vec<f32>; 3],
) -> Result<LocalExpertFallback, String> {
    let mut bufs = Vec::with_capacity(n_experts * 3);
    let mut slabs = Vec::with_capacity(n_experts * 3);
    let mut planes = Vec::with_capacity(n_experts);
    for eid in 0..n_experts {
        let mut addrs = [0u64; 3];
        for j in 0..3 {
            let m = c.projection_matrix(&switch_names[j], Some(eid))?;
            let total = m.data.len()
                + m.native_quant.map_or(0, |nq| nq.scales.len())
                + m.affine.map_or(0, |a| a.scales.len() + a.biases.len());
            let mut b = OpsBuffer::new(gpu, total, true)?;
            let dst = b.as_mut_slice::<u8>(total);
            dst[..m.data.len()].copy_from_slice(m.data);
            if let Some(nq) = m.native_quant {
                dst[m.data.len()..m.data.len() + nq.scales.len()].copy_from_slice(nq.scales);
            } else if let Some(a) = m.affine {
                let s_off = m.data.len();
                let b_off = s_off + a.scales.len();
                dst[s_off..b_off].copy_from_slice(a.scales);
                dst[b_off..b_off + a.biases.len()].copy_from_slice(a.biases);
            }
            addrs[j] = b.gpu_address();
            slabs.push(b.raw());
            bufs.push(b);
        }
        planes.push(OpsMoePlanePtr {
            gate_addr: addrs[0],
            up_addr: addrs[1],
            down_addr: addrs[2],
            gate_scale2: scales2[0][eid],
            up_scale2: scales2[1][eid],
            down_scale2: scales2[2][eid],
            pad: 0,
        });
    }
    Ok(LocalExpertFallback { _bufs: bufs, slabs, planes })
}

impl Inkling2 {
    pub(crate) fn new(c: &Checkpoint) -> Result<Self, String> {
        let cfg = Inkling2Config::from_checkpoint(c)?;
        let gpu = c.gpu()?;
        let kv_int8 = c.kv_cache() == KvCacheMode::Int8;
        let (prefix, head_name) = resolve_prefixes(c);
        let embed_name = format!("{prefix}.embed_tokens");
        let embed_norm = upload_f32_tensor(c, gpu, &format!("{prefix}.embed_norm.weight"))?;
        let final_res_q = upload_f32_tensor(c, gpu, &format!("{prefix}.final_input.query"))?;
        let final_norm = upload_f32_tensor(c, gpu, &format!("{prefix}.norm.weight"))?;
        let lm_head = c.native_projection(&head_name)?;
        if !lm_head.is_packed() {
            return Err(format!("inkling2: {head_name} requires GPU shared cache budget"));
        }

        let mut message_queries = Vec::new();
        if let Some(lc) = &cfg.loop_cfg {
            let core_len = lc.core_end - lc.core_start;
            let all_mq = c.values(&format!("{prefix}.message_queries"))?;
            let per_layer = 4 * cfg.hidden;
            if all_mq.len() != core_len * per_layer {
                return Err(format!(
                    "inkling2: message_queries len {} != expected {}",
                    all_mq.len(),
                    core_len * per_layer
                ));
            }
            for i in 0..core_len {
                message_queries.push(upload_f32_slice(
                    gpu,
                    &all_mq[i * per_layer..(i + 1) * per_layer],
                )?);
            }
        }

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let lp = format!("{prefix}.layers.{i}");
            let is_sliding = cfg.is_sliding(i);
            let is_block_boundary = (i % cfg.layers_per_block) == 0;
            let (nq, nk, hd) = cfg.layer_heads(i);
            let sliding = if is_sliding { cfg.sliding_window } else { 0 };
            let rel_extent = if sliding > 0 { sliding } else { cfg.rel_extent };

            let attn_res_q = if i > 0 {
                Some(upload_f32_tensor(c, gpu, &format!("{lp}.attention_input.query"))?)
            } else {
                None
            };
            let mlp_res_q = upload_f32_tensor(c, gpu, &format!("{lp}.mlp_input.query"))?;
            let (input_norm, q_norm, k_norm, v_norm) = if is_sliding {
                (
                    Some(upload_f32_tensor(c, gpu, &format!("{lp}.input_layernorm.weight"))?),
                    None,
                    None,
                    None,
                )
            } else {
                (
                    None,
                    Some(upload_f32_tensor(c, gpu, &format!("{lp}.q_input_layernorm.weight"))?),
                    Some(upload_f32_tensor(c, gpu, &format!("{lp}.k_input_layernorm.weight"))?),
                    Some(upload_f32_tensor(c, gpu, &format!("{lp}.v_input_layernorm.weight"))?),
                )
            };
            let post_attn_norm =
                upload_f32_tensor(c, gpu, &format!("{lp}.post_attention_layernorm.weight"))?;

            let ap = format!("{lp}.self_attn");
            let q_proj = c.native_projection(&format!("{ap}.q_proj"))?;
            let k_proj = c.native_projection(&format!("{ap}.k_proj"))?;
            let v_proj = c.native_projection(&format!("{ap}.v_proj"))?;
            let r_proj = c.native_projection(&format!("{ap}.r_proj"))?;
            let o_proj = c.native_projection(&format!("{ap}.o_proj"))?;
            let gate_proj = c.native_projection(&format!("{ap}.gate_proj"))?;
            let sink_proj = c.native_projection(&format!("{ap}.sink_proj"))?;
            let q_scale = upload_f32_tensor(c, gpu, &format!("{ap}.q_scale"))?;
            let rel_scale = upload_f32_tensor(c, gpu, &format!("{ap}.rel_scale"))?;
            let rel_proj = upload_f32_tensor(c, gpu, &format!("{ap}.rel_proj"))?;

            let kv_conv = if is_sliding {
                KvConvWeights::Static {
                    k_w: upload_f32_tensor(c, gpu, &format!("{ap}.k_sconv.conv.weight"))?,
                    v_w: upload_f32_tensor(c, gpu, &format!("{ap}.v_sconv.conv.weight"))?,
                }
            } else {
                KvConvWeights::Dynamic {
                    k_static: upload_f32_tensor(c, gpu, &format!("{ap}.k_sconv.static_weight"))?,
                    k_proj: c.native_projection(&format!("{ap}.k_sconv.weight_proj"))?,
                    v_static: upload_f32_tensor(c, gpu, &format!("{ap}.v_sconv.static_weight"))?,
                    v_proj: c.native_projection(&format!("{ap}.v_sconv.weight_proj"))?,
                }
            };
            let attn_sconv_w = upload_f32_tensor(c, gpu, &format!("{lp}.attn_sconv.conv.weight"))?;
            let mlp_sconv_w = upload_f32_tensor(c, gpu, &format!("{lp}.mlp_sconv.conv.weight"))?;

            let router_proj = c.raw_native_projection(&format!("{lp}.mlp.gate_weight"))?;
            let router_bias = if cfg.use_gate_bias && c.has(&format!("{lp}.mlp.e_score_correction_bias")) {
                Some(upload_f32_tensor(c, gpu, &format!("{lp}.mlp.e_score_correction_bias"))?)
            } else {
                None
            };

            let controllers = if cfg
                .loop_cfg
                .as_ref()
                .is_some_and(|lc| i >= lc.core_start && i < lc.core_end)
            {
                let mut arr = Vec::with_capacity(4);
                for cname in ["attn", "k", "v", "mlp"] {
                    let cp = format!("{lp}.controllers.{cname}");
                    arr.push(ControllerWeights {
                        down: c.raw_native_projection(&format!("{cp}.down_weight"))?,
                        forget: c.raw_native_projection(&format!("{cp}.forget_weight"))?,
                        gain: c.raw_native_projection(&format!("{cp}.gain_weight"))?,
                    });
                }
                let [a, k, v, m] = arr.try_into().ok().unwrap();
                Some([a, k, v, m])
            } else {
                None
            };

            let switch_names = [
                format!("{lp}.mlp.switch_mlp.gate_proj"),
                format!("{lp}.mlp.switch_mlp.up_proj"),
                format!("{lp}.mlp.switch_mlp.down_proj"),
            ];
            let mut plane_bytes = [0u32; 3];
            let mut scales2 = [
                vec![1.0f32; cfg.n_experts],
                vec![1.0f32; cfg.n_experts],
                vec![1.0f32; cfg.n_experts],
            ];
            let mut moe_fmt = 2u32;
            for j in 0..3 {
                plane_bytes[j] = c.expert_plane_bytes(&switch_names[j])?;
                if let Some((qfmt, sc)) = c.expert_native_quant_spec(&switch_names[j])? {
                    let code = match qfmt {
                        QuantFormat::NvFp4 => 0u32,
                        QuantFormat::MxFp8 => 1u32,
                        other => {
                            return Err(format!(
                                "inkling2: unsupported native expert quant {other:?} on {}",
                                switch_names[j]
                            ));
                        }
                    };
                    if j == 0 {
                        moe_fmt = code;
                    } else if moe_fmt != code {
                        return Err(format!(
                            "inkling2: mixed expert quant formats within layer {i} ({} != {moe_fmt})",
                            switch_names[j]
                        ));
                    }
                    scales2[j] = sc;
                } else {
                    let Some((bits, group, _)) = c.expert_affine_spec(&switch_names[j])? else {
                        return Err(format!(
                            "inkling2: unsupported expert weight format on {}",
                            switch_names[j]
                        ));
                    };
                    if bits != 4 || group != 64 {
                        return Err(format!(
                            "inkling2: expected affine 4-bit g64 experts on {}, got {bits}-bit g{group}",
                            switch_names[j]
                        ));
                    }
                    moe_fmt = 2u32;
                }
            }

            // Use bounded SLRU ExpertCache for real models (plane >= 16 KiB & cache active);
            // fall back to direct local GPU buffers for tiny synthetic unit-test fixtures.
            let slab_ok = c.expert_cache().is_some()
                && plane_bytes.iter().all(|&b| b >= 16384 && b % 256 == 0);
            let local_experts = if slab_ok {
                None
            } else {
                Some(build_local_expert_fallback(
                    c,
                    gpu,
                    &switch_names,
                    cfg.n_experts,
                    &scales2,
                )?)
            };

            let dyn_aff4_ok = match &kv_conv {
                KvConvWeights::Static { .. } => true,
                KvConvWeights::Dynamic { k_proj: dk, v_proj: dv, .. } => {
                    dk.is_affine4_g64() && dv.is_affine4_g64()
                }
            };
            let fast_decode_attn = (cfg.hidden & 3) == 0
                && q_proj.is_affine4_g64()
                && k_proj.is_affine4_g64()
                && v_proj.is_affine4_g64()
                && r_proj.is_affine4_g64()
                && gate_proj.is_affine4_g64()
                && sink_proj.is_affine4_g64()
                && dyn_aff4_ok;
            let fast_decode_o_proj = o_proj.is_affine4_g64();
            let fast_decode_ctrl = (cfg.hidden & 3) == 0
                && controllers.as_ref().is_some_and(|cs| {
                    cs.iter().all(|ct| {
                        matches!(
                            (ct.down.bf16_dense_raw(), ct.forget.bf16_dense_raw(), ct.gain.bf16_dense_raw()),
                            (Some((_, _, dr, dc)), Some((_, _, fr, fc)), Some((_, _, gr, gc)))
                                if dc == 2 * cfg.hidden && fr == cfg.hidden && gr == cfg.hidden
                                    && dr == fc && fc == gc && dr <= 128 && (dr & 3) == 0
                        )
                    })
                });
            let fast_decode_router = matches!(
                router_proj.bf16_dense_raw(),
                Some((_, _, rr, rc)) if rr <= 512 && rc >= 512 && (rc & 15) == 0
            );

            layers.push(LayerWeights {
                is_sliding,
                is_block_boundary,
                nq,
                nk,
                hd,
                sliding,
                rel_extent,
                attn_res_q,
                mlp_res_q,
                input_norm,
                q_norm,
                k_norm,
                v_norm,
                post_attn_norm,
                q_proj,
                k_proj,
                v_proj,
                r_proj,
                o_proj,
                gate_proj,
                sink_proj,
                q_scale,
                rel_scale,
                rel_proj,
                kv_conv,
                attn_sconv_w,
                mlp_sconv_w,
                router_proj,
                router_bias,
                controllers,
                switch_names,
                moe_fmt,
                plane_bytes,
                scales2,
                local_experts,
                fast_decode_attn,
                fast_decode_o_proj,
                fast_decode_ctrl,
                fast_decode_router,
            });
        }

        let mut visits = Vec::with_capacity(cfg.layer_indices.len());
        for &li in &cfg.layer_indices {
            let l = &layers[li];
            visits.push(VisitCache::new(gpu, cfg.hidden, l.nk, l.hd, l.sliding, kv_int8)?);
        }
        // Zero all 4*N conv states in ONE single Metal blit command buffer instead of 192 sync waits!
        {
            let zero_refs: Vec<&OpsBuffer> = visits.iter().flat_map(|v| v.convs.iter()).collect();
            OpsBuffer::zero_many(gpu, &zero_refs);
        }
        let scratch = Scratch::new(gpu, &cfg, 1)?;
        let limit = cfg.max_pos.min(131_072);

        Ok(Self {
            cfg,
            kv_int8,
            limit,
            has_mtp: c.has_inkling2_mtp(),
            mtp_active: false,
            embed_name,
            embed_norm,
            final_res_q,
            final_norm,
            lm_head,
            message_queries,
            layers,
            visits,
            scratch,
            dspark: None,
            pending_mtp_commit: None,
            taps: None,
            conv_hist: Vec::new(),
            tape: OpsTape::default(),
            emb_scratch: Vec::new(),
            sorted_scratch: Vec::new(),
            buckets_scratch: Vec::new(),
            cached_resident_key: None,
            cached_resident_slabs: Vec::new(),
        })
    }

    pub(crate) fn can_verify(&self) -> bool {
        self.cfg.n_experts <= 512
    }

    pub(crate) fn has_mtp(&self) -> bool {
        self.has_mtp
    }

    fn ensure_conv_hist(&mut self, gpu: &Linear) -> Result<(), String> {
        if self.conv_hist.len() == self.visits.len() {
            return Ok(());
        }
        let h = self.cfg.hidden;
        let mut hist = Vec::with_capacity(self.visits.len());
        for vc in &self.visits {
            let kv_b = 11 * vc.nk * vc.hd * 4;
            let h_b = 11 * h * 4;
            hist.push([
                OpsBuffer::new(gpu, kv_b, false)?,
                OpsBuffer::new(gpu, kv_b, false)?,
                OpsBuffer::new(gpu, h_b, false)?,
                OpsBuffer::new(gpu, h_b, false)?,
            ]);
        }
        self.conv_hist = hist;
        Ok(())
    }

    pub(crate) fn enable_mtp(&mut self, c: &Checkpoint) -> Result<(), String> {
        if !self.has_mtp {
            return Ok(());
        }
        let gpu = c.gpu()?;
        if self.dspark.is_none() {
            let model = c.dspark_model()?;
            let session = DsparkSession::new(model, gpu, self.kv_int8)?;
            let n_taps = session.target_layer_ids().len();
            self.taps = Some(OpsBuffer::new(
                gpu,
                n_taps * self.scratch.cap * self.cfg.hidden * 4,
                false,
            )?);
            self.dspark = Some(session);
        }
        self.ensure_conv_hist(gpu)?;
        self.mtp_active = true;
        Ok(())
    }

    fn encode_conv_restore(&mut self, keep: usize) {
        let h = self.cfg.hidden;
        for (vc, ch) in self.visits.iter().zip(&self.conv_hist) {
            let kv_ch = vc.nk * vc.hd;
            self.tape.conv_hist(vc.convs[0].as_buf(), None, ch[0].as_buf(), keep, kv_ch, true);
            self.tape.conv_hist(vc.convs[1].as_buf(), None, ch[1].as_buf(), keep, kv_ch, true);
            self.tape.conv_hist(vc.convs[2].as_buf(), None, ch[2].as_buf(), keep, h, true);
            self.tape.conv_hist(vc.convs[3].as_buf(), None, ch[3].as_buf(), keep, h, true);
        }
    }

    fn flush_pending_mtp(&mut self, gpu: &Linear) -> Result<(), String> {
        let Some(commit) = self.pending_mtp_commit.take() else {
            return Ok(());
        };
        if let Some(ds) = &mut self.dspark {
            ds.prepare_ingest(gpu, commit.base_pos, commit.keep)?;
        }
        self.tape.clear();
        if commit.keep < commit.verify_count {
            self.encode_conv_restore(commit.keep);
        }
        if let (Some(ds), Some(taps)) = (&mut self.dspark, &self.taps) {
            ds.encode_ingest(
                &mut self.tape,
                taps.as_buf(),
                commit.base_pos,
                commit.keep,
                commit.verify_count,
                true,
            );
        }
        self.tape.execute(gpu, &[])?;
        self.tape.clear();
        Ok(())
    }

    pub(crate) fn propose_mtp(
        &mut self,
        c: &Checkpoint,
        anchor_token: u32,
        max_drafts: usize,
    ) -> Result<Vec<u32>, String> {
        if !self.mtp_active || max_drafts == 0 || self.dspark.is_none() {
            return Ok(Vec::new());
        }
        let gpu = c.gpu()?;
        self.emb_scratch.clear();
        c.row_into(&self.embed_name, anchor_token as usize, &mut self.emb_scratch)?;

        let pending = self.pending_mtp_commit.take();
        if let Some(cm) = &pending {
            self.dspark
                .as_mut()
                .unwrap()
                .prepare_ingest(gpu, cm.base_pos, cm.keep)?;
        } else {
            let pos = self.dspark.as_ref().unwrap().ctx_pos;
            self.dspark.as_mut().unwrap().prepare_ingest(gpu, pos, 0)?;
        }

        self.tape.clear();
        if let Some(cm) = pending {
            if cm.keep < cm.verify_count {
                self.encode_conv_restore(cm.keep);
            }
            let taps_buf = self.taps.as_ref().unwrap().as_buf();
            self.dspark.as_mut().unwrap().encode_ingest(
                &mut self.tape,
                taps_buf,
                cm.base_pos,
                cm.keep,
                cm.verify_count,
                true,
            );
        }

        let n_drafts = max_drafts.min(self.dspark.as_ref().unwrap().max_drafts());
        let embed_norm = self.embed_norm.as_buf();
        let lm_head = self.lm_head;
        self.dspark.as_mut().unwrap().encode_propose(
            &mut self.tape,
            embed_norm,
            lm_head,
            anchor_token,
            &self.emb_scratch,
            n_drafts,
        );
        self.tape.execute(gpu, &[])?;
        self.tape.clear();
        let drafts = self.dspark.as_ref().unwrap().read_drafts(n_drafts);
        Ok(drafts)
    }

    pub(crate) fn verify_greedy_mtp(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start: usize,
    ) -> Result<(Vec<u32>, usize), String> {
        if tokens.is_empty() || tokens.len() > 8 {
            return Err(format!("inkling2 verify window {} out of 1..=8", tokens.len()));
        }
        let gpu = c.gpu()?;
        self.flush_pending_mtp(gpu)?;
        if tokens.len() == 1 {
            let (_, ids) = self.forward_chunk(
                c,
                tokens,
                start,
                ChunkMode::EmitLast { need_logits: false },
            )?;
            return Ok((ids, 0));
        }
        self.ensure_conv_hist(gpu)?;
        let (_, target_ids) = self.forward_chunk(c, tokens, start, ChunkMode::VerifyAll)?;
        let accepted = target_ids
            .iter()
            .zip(&tokens[1..])
            .take_while(|(a, b)| a == b)
            .count();
        let keep = accepted + 1;
        if self.mtp_active && self.dspark.is_some() {
            self.pending_mtp_commit = Some(PendingMtpCommit {
                base_pos: start,
                verify_count: tokens.len(),
                keep,
            });
        } else if keep < tokens.len() {
            self.tape.clear();
            self.encode_conv_restore(keep);
            self.tape.execute(gpu, &[])?;
            self.tape.clear();
        }
        Ok((target_ids[..keep].to_vec(), 0))
    }

    pub(crate) fn context_limit(&self) -> usize {
        self.limit
    }

    pub(crate) fn set_context_limit(&mut self, max_len: usize) {
        self.limit = max_len.clamp(1, self.cfg.max_pos);
    }

    pub(crate) fn vocab_size(&self) -> usize {
        self.cfg.unpadded_vocab
    }

    fn ensure_scratch(&mut self, gpu: &Linear, count: usize) -> Result<(), String> {
        if count > self.scratch.cap {
            let new_cap = count.next_power_of_two();
            self.scratch = Scratch::new(gpu, &self.cfg, new_cap)?;
            if let Some(ds) = &self.dspark {
                let n_taps = ds.target_layer_ids().len();
                self.taps = Some(OpsBuffer::new(
                    gpu,
                    n_taps * new_cap * self.cfg.hidden * 4,
                    false,
                )?);
            }
            self.cached_resident_key = None;
            self.cached_resident_slabs.clear();
        }
        Ok(())
    }

    /// Encode one MessageController blend: `out = (1 - tanh(forget)) * x + tanh(gain) * msg`.
    #[allow(clippy::too_many_arguments)]
    fn encode_controller(
        tape: &mut OpsTape,
        ctrl: &ControllerWeights,
        x: OpsBuf,
        msg: OpsBuf,
        out: OpsBuf,
        pair: OpsBuf,
        hid: OpsBuf,
        forget: OpsBuf,
        gain: OpsBuf,
        count: usize,
        hidden: usize,
        eps: f32,
    ) {
        tape.message_pair_norm(x, msg, pair, count, hidden, eps);
        tape.project(ctrl.down, pair, OpsBuf::NULL, OpsBuf::NULL, hid, count, false);
        if count <= 8 {
            if let (Some((fb, fo, frows, fcols)), Some((gb, go, grows, gcols))) =
                (ctrl.forget.bf16_dense_raw(), ctrl.gain.bf16_dense_raw())
            {
                if frows == hidden && grows == hidden && fcols == gcols && fcols <= 128 && fcols % 4 == 0 {
                    tape.message_gate_proj_apply(
                        x,
                        msg,
                        hid,
                        OpsBuf::from_raw(fb, fo),
                        OpsBuf::from_raw(gb, go),
                        out,
                        count,
                        hidden,
                        fcols,
                    );
                    return;
                }
            }
        }
        tape.project(ctrl.forget, hid, OpsBuf::NULL, OpsBuf::NULL, forget, count, false);
        tape.project(ctrl.gain, hid, OpsBuf::NULL, OpsBuf::NULL, gain, count, false);
        tape.message_gate_apply(x, msg, forget, gain, out, count * hidden);
    }

    /// Advance KV and conv caches without computing final logits.
    pub(crate) fn advance_tokens(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        pos: usize,
    ) -> Result<(), String> {
        if tokens.is_empty() {
            return Err("inkling2: empty token slice".into());
        }
        if pos + tokens.len() > self.limit {
            return Err(format!(
                "inkling2: position {} exceeds context limit {}",
                pos + tokens.len(),
                self.limit
            ));
        }
        let gpu = c.gpu()?;
        self.flush_pending_mtp(gpu)?;
        let mut cur_pos = pos;
        let mut off = 0usize;
        while off < tokens.len() {
            if crate::interrupted() {
                return Err("interrupted".into());
            }
            let take = (tokens.len() - off).min(PREFILL_CHUNK);
            let _ = self.forward_chunk(c, &tokens[off..off + take], cur_pos, ChunkMode::Advance)?;
            cur_pos += take;
            off += take;
        }
        Ok(())
    }

    /// Forward `tokens` starting at logical position `pos`, returning logits for the LAST token
    /// (length `unpadded_vocab` when `need_logits` is true) and the greedy token ID.
    pub(crate) fn forward_tokens(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        pos: usize,
        need_logits: bool,
    ) -> Result<(Vec<f32>, u32), String> {
        if tokens.is_empty() {
            return Err("inkling2: empty token slice".into());
        }
        if pos + tokens.len() > self.limit {
            return Err(format!(
                "inkling2: position {} exceeds context limit {}",
                pos + tokens.len(),
                self.limit
            ));
        }
        let gpu = c.gpu()?;
        self.flush_pending_mtp(gpu)?;
        let mut last_logits = Vec::new();
        let mut last_tok = 0u32;
        let mut cur_pos = pos;
        let total = tokens.len();
        let mut off = 0usize;
        while off < total {
            if crate::interrupted() {
                return Err("interrupted".into());
            }
            let take = (total - off).min(PREFILL_CHUNK);
            let is_last = off + take == total;
            let mode = if is_last {
                ChunkMode::EmitLast { need_logits }
            } else {
                ChunkMode::Advance
            };
            let (lg, ids) = self.forward_chunk(c, &tokens[off..off + take], cur_pos, mode)?;
            if is_last {
                last_logits = lg;
                last_tok = ids[0];
            }
            cur_pos += take;
            off += take;
        }
        Ok((last_logits, last_tok))
    }

    fn forward_chunk(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        base_pos: usize,
        mode: ChunkMode,
    ) -> Result<(Vec<f32>, Vec<u32>), String> {
        let gpu = c.gpu()?;
        let count = tokens.len();
        let h = self.cfg.hidden;
        let eps = self.cfg.eps;
        let use_nax = count >= 16;
        let verify_mode = mode == ChunkMode::VerifyAll;
        let inv_s5 = 5.0f32.sqrt().recip();
        let inv_s9 = 1.0f32 / 3.0f32;

        self.ensure_scratch(gpu, count)?;
        for vc in &mut self.visits {
            vc.ensure_cap(gpu, base_pos + count, base_pos)?;
        }
        let capture_taps = self.mtp_active && self.dspark.is_some() && self.taps.is_some();
        if capture_taps && !verify_mode {
            self.dspark.as_mut().unwrap().prepare_ingest(gpu, base_pos, count)?;
        }
        let tap_ids: Vec<usize> = if capture_taps {
            self.dspark.as_ref().unwrap().target_layer_ids().to_vec()
        } else {
            Vec::new()
        };
        let taps_buf_opt = if capture_taps {
            Some(self.taps.as_ref().unwrap().as_buf())
        } else {
            None
        };

        // Embed tokens into shared `x_cur` (host -> GPU zero-copy UMA, reusing scratch Vec).
        {
            self.emb_scratch.clear();
            self.emb_scratch.reserve(count * h);
            for &tok in tokens {
                c.row_into(&self.embed_name, tok as usize, &mut self.emb_scratch)?;
            }
            self.scratch
                .x_cur
                .as_mut_slice::<f32>(count * h)
                .copy_from_slice(&self.emb_scratch);
        }

        // O(1) resident-table cache check: avoids 9,216 HashMap lookups/token once warm (~7.5ms/tok saved!).
        let cur_cache_key = match c.expert_cache() {
            Some(ec) => {
                let st = ec.stats();
                (st.misses, st.evictions, st.resident_bytes)
            }
            None => (usize::MAX, usize::MAX, usize::MAX),
        };
        let mut all_resident = self.cfg.n_experts <= 512;
        if all_resident && self.cached_resident_key != Some(cur_cache_key) {
            self.cached_resident_slabs.clear();
            let mut seen_slabs: HashSet<usize> = HashSet::new();
            for (li, layer) in self.layers.iter().enumerate() {
                if let Some(loc) = &layer.local_experts {
                    self.scratch.moe_planes[li]
                        .as_mut_slice::<OpsMoePlanePtr>(self.cfg.n_experts)
                        .copy_from_slice(&loc.planes);
                    for &s in &loc.slabs {
                        if seen_slabs.insert(s as usize) {
                            self.cached_resident_slabs.push(s);
                        }
                    }
                } else if let Some((addrs, slabs)) = c.try_all_experts_resident_vec(
                    &layer.switch_names,
                    self.cfg.n_experts,
                    layer.plane_bytes,
                ) {
                    let dst = self.scratch.moe_planes[li]
                        .as_mut_slice::<OpsMoePlanePtr>(self.cfg.n_experts);
                    for eid in 0..self.cfg.n_experts {
                        dst[eid] = OpsMoePlanePtr {
                            gate_addr: addrs[eid][0],
                            up_addr: addrs[eid][1],
                            down_addr: addrs[eid][2],
                            gate_scale2: layer.scales2[0][eid],
                            up_scale2: layer.scales2[1][eid],
                            down_scale2: layer.scales2[2][eid],
                            pad: 0,
                        };
                    }
                    for s in slabs {
                        if seen_slabs.insert(s as usize) {
                            self.cached_resident_slabs.push(s);
                        }
                    }
                } else {
                    all_resident = false;
                    self.cached_resident_key = None;
                    self.cached_resident_slabs.clear();
                    break;
                }
            }
            if all_resident {
                self.cached_resident_key = Some(cur_cache_key);
            }
        }

        self.tape.clear();
        // Embed RMSNorm
        self.tape.rms_norm(
            self.scratch.x_cur.as_buf(),
            None,
            Some(self.embed_norm.as_buf()),
            self.scratch.x_cur.as_buf(),
            count,
            h,
            eps,
            0.0,
        );

        let block_bytes = count * h * 4;
        let mut n_blocks = 0usize;
        let mut prelude_blocks = 0usize;
        let mut bank_len = 0usize;

        let n_visits = self.cfg.layer_indices.len();
        for visit in 0..n_visits {
            let li = self.cfg.layer_indices[visit];
            // 1) Looped-core pass transition (`core_start`)
            if let Some(lc) = &self.cfg.loop_cfg {
                if li == lc.core_start {
                    if visit == li {
                        self.tape.copy_buf(
                            self.scratch.x_cur.as_buf(),
                            self.scratch.prelude_x.as_buf(),
                            block_bytes,
                        );
                        prelude_blocks = n_blocks;
                    } else {
                        // bank = unweighted_rms_norm([blocks[prelude_blocks + 1 .. n_blocks], x_cur])
                        let mut bi = 0usize;
                        for sb in (prelude_blocks + 1)..n_blocks {
                            self.tape.rms_norm(
                                self.scratch.blocks.at(sb * block_bytes),
                                None,
                                None,
                                self.scratch.bank.at(bi * block_bytes),
                                count,
                                h,
                                1e-6,
                                0.0,
                            );
                            bi += 1;
                        }
                        self.tape.rms_norm(
                            self.scratch.x_cur.as_buf(),
                            None,
                            None,
                            self.scratch.bank.at(bi * block_bytes),
                            count,
                            h,
                            1e-6,
                            0.0,
                        );
                        bi += 1;
                        bank_len = bi;
                        self.tape.copy_buf(
                            self.scratch.prelude_x.as_buf(),
                            self.scratch.x_cur.as_buf(),
                            block_bytes,
                        );
                        n_blocks = prelude_blocks;
                    }
                }
            }

            // Capture target tap BEFORE visit runs (exact SGLang `_capture(visit, state.partial)`).
            if let Some(taps_buf) = taps_buf_opt {
                if let Some(ti) = tap_ids.iter().position(|&v| v == visit) {
                    self.tape.copy_buf(
                        self.scratch.x_cur.as_buf(),
                        taps_buf.at(ti * block_bytes),
                        block_bytes,
                    );
                }
            }

            let has_messages = bank_len > 0
                && self
                    .cfg
                    .loop_cfg
                    .as_ref()
                    .is_some_and(|lc| li >= lc.core_start && li < lc.core_end);
            if has_messages {
                let lc = self.cfg.loop_cfg.as_ref().unwrap();
                let mq = &self.message_queries[li - lc.core_start];
                self.tape.attn_residual(
                    self.scratch.bank.as_buf(),
                    None,
                    mq.as_buf(),
                    self.scratch.messages.as_buf(),
                    count,
                    h,
                    bank_len,
                    4,
                    false,
                    true,
                    1e-6,
                );
            }

            let layer = &self.layers[li];
            let vc = &self.visits[visit];
            let decode1 = count == 1 && (h & 3) == 0;
            let decode_small = count <= 8 && (h & 3) == 0;

            // 2) Attention input Block AttentionResidual + 3) MessageControllers + Input RMSNorm(s)
            //    + 4) Q / R / Gate / Sink / K / V projections
            let mut fused_attn_done = false;
            if decode_small && layer.fast_decode_attn {
                if !has_messages {
                    let (q_in_buf, k_in_buf, v_in_buf) = if let Some(q_res) = &layer.attn_res_q {
                        if layer.is_sliding {
                            let nw = layer.input_norm.as_ref().unwrap().as_buf();
                            self.tape.attn_residual_norm(
                                self.scratch.blocks.as_buf(),
                                Some(self.scratch.x_cur.as_buf()),
                                q_res.as_buf(),
                                &[self.scratch.q_in.as_buf()],
                                Some(&[nw]),
                                count,
                                h,
                                n_blocks,
                                self.cfg.attn_res_norm_values,
                                false,
                                1e-6,
                                eps,
                            );
                            (self.scratch.q_in.as_buf(), self.scratch.q_in.as_buf(), self.scratch.q_in.as_buf())
                        } else {
                            let outs = [
                                self.scratch.q_in.as_buf(),
                                self.scratch.k_in.as_buf(),
                                self.scratch.v_in.as_buf(),
                            ];
                            let gammas = [
                                layer.q_norm.as_ref().unwrap().as_buf(),
                                layer.k_norm.as_ref().unwrap().as_buf(),
                                layer.v_norm.as_ref().unwrap().as_buf(),
                            ];
                            self.tape.attn_residual_norm(
                                self.scratch.blocks.as_buf(),
                                Some(self.scratch.x_cur.as_buf()),
                                q_res.as_buf(),
                                &outs,
                                Some(&gammas),
                                count,
                                h,
                                n_blocks,
                                self.cfg.attn_res_norm_values,
                                false,
                                1e-6,
                                eps,
                            );
                            (outs[0], outs[1], outs[2])
                        }
                    } else if layer.is_sliding {
                        let nw = layer.input_norm.as_ref().unwrap().as_buf();
                        self.tape.rms_norm(
                            self.scratch.x_cur.as_buf(), None, Some(nw),
                            self.scratch.q_in.as_buf(), count, h, eps, 0.0,
                        );
                        (self.scratch.q_in.as_buf(), self.scratch.q_in.as_buf(), self.scratch.q_in.as_buf())
                    } else {
                        let dsts = [self.scratch.q_in.as_buf(), self.scratch.k_in.as_buf(), self.scratch.v_in.as_buf()];
                        let norms = [
                            layer.q_norm.as_ref().unwrap().as_buf(),
                            layer.k_norm.as_ref().unwrap().as_buf(),
                            layer.v_norm.as_ref().unwrap().as_buf(),
                        ];
                        for p in 0..3 {
                            self.tape.rms_norm(self.scratch.x_cur.as_buf(), None, Some(norms[p]), dsts[p], count, h, eps, 0.0);
                        }
                        (dsts[0], dsts[1], dsts[2])
                    };

                    // ALL 6 (sliding) or ALL 8 (global) QKV+R+Gate+Sink+dyn projections in ONE fused Metal launch!
                    if let KvConvWeights::Dynamic { k_proj: dk, v_proj: dv, .. } = &layer.kv_conv {
                        self.tape.project_multi_fused(
                            &[
                                (layer.q_proj,    q_in_buf, None, None, self.scratch.attn_q.as_buf()),
                                (layer.r_proj,    q_in_buf, None, None, self.scratch.attn_r.as_buf()),
                                (layer.gate_proj, q_in_buf, None, None, self.scratch.attn_gate.as_buf()),
                                (layer.sink_proj, q_in_buf, None, None, self.scratch.attn_sink.as_buf()),
                                (layer.k_proj,    k_in_buf, None, None, self.scratch.attn_k.as_buf()),
                                (*dk,             k_in_buf, None, None, self.scratch.dyn_kw.as_buf()),
                                (layer.v_proj,    v_in_buf, None, None, self.scratch.attn_v.as_buf()),
                                (*dv,             v_in_buf, None, None, self.scratch.dyn_vw.as_buf()),
                            ],
                            self.scratch.x_h.as_buf(),
                            self.scratch.x_sum.as_buf(),
                            count, eps, None,
                        );
                    } else {
                        self.tape.project_multi_fused(
                            &[
                                (layer.q_proj,    q_in_buf, None, None, self.scratch.attn_q.as_buf()),
                                (layer.r_proj,    q_in_buf, None, None, self.scratch.attn_r.as_buf()),
                                (layer.gate_proj, q_in_buf, None, None, self.scratch.attn_gate.as_buf()),
                                (layer.sink_proj, q_in_buf, None, None, self.scratch.attn_sink.as_buf()),
                                (layer.k_proj,    k_in_buf, None, None, self.scratch.attn_k.as_buf()),
                                (layer.v_proj,    v_in_buf, None, None, self.scratch.attn_v.as_buf()),
                            ],
                            self.scratch.x_h.as_buf(),
                            self.scratch.x_sum.as_buf(),
                            count, eps, None,
                        );
                    }
                    fused_attn_done = true;
                } else if layer.fast_decode_ctrl {
                    // Has loop messages: run attn_residual, batched MessageController down+gate (with atomic norm_sq),
                    // then ONE fused Q/R/Gate/Sink/K/V/(dyn_kw/dyn_vw) launch with on-the-fly RMSNorm (0 RmsNorm launches!).
                    let n_mixed = if let Some(q_res) = &layer.attn_res_q {
                        let nq_res = if layer.is_sliding { 1 } else { 3 };
                        self.tape.attn_residual(
                            self.scratch.blocks.as_buf(),
                            Some(self.scratch.x_cur.as_buf()),
                            q_res.as_buf(),
                            self.scratch.mixed.as_buf(),
                            count, h, n_blocks, nq_res,
                            self.cfg.attn_res_norm_values, false, 1e-6,
                        );
                        nq_res
                    } else {
                        0
                    };
                    let src_p = |part: usize| -> OpsBuf {
                        if n_mixed == 0 { self.scratch.x_cur.as_buf() }
                        else { self.scratch.mixed.at(part.min(n_mixed - 1) * block_bytes) }
                    };
                    let ctrls = layer.controllers.as_ref().unwrap();
                    let rank = self.cfg.loop_cfg.as_ref().unwrap().gate_rank;
                    self.tape.msg_ctrl_down_batch(
                        &[
                            (src_p(0), self.scratch.messages.at(0 * block_bytes), ctrls[0].down, self.scratch.msg_hid[0].as_buf(), Some(self.scratch.norm_sq[0].as_buf())),
                            (src_p(1), self.scratch.messages.at(1 * block_bytes), ctrls[1].down, self.scratch.msg_hid[1].as_buf(), Some(self.scratch.norm_sq[1].as_buf())),
                            (src_p(2), self.scratch.messages.at(2 * block_bytes), ctrls[2].down, self.scratch.msg_hid[2].as_buf(), Some(self.scratch.norm_sq[2].as_buf())),
                        ],
                        count, h, rank, eps,
                    );
                    self.tape.msg_gate_batch(
                        &[
                            (src_p(0), self.scratch.messages.at(0 * block_bytes), self.scratch.msg_hid[0].as_buf(), ctrls[0].forget, ctrls[0].gain, self.scratch.x_norm[0].as_buf(), Some(self.scratch.norm_sq[0].as_buf())),
                            (src_p(1), self.scratch.messages.at(1 * block_bytes), self.scratch.msg_hid[1].as_buf(), ctrls[1].forget, ctrls[1].gain, self.scratch.x_norm[1].as_buf(), Some(self.scratch.norm_sq[1].as_buf())),
                            (src_p(2), self.scratch.messages.at(2 * block_bytes), self.scratch.msg_hid[2].as_buf(), ctrls[2].forget, ctrls[2].gain, self.scratch.x_norm[2].as_buf(), Some(self.scratch.norm_sq[2].as_buf())),
                        ],
                        count, h, rank,
                    );
                    let norms = if layer.is_sliding {
                        let w = layer.input_norm.as_ref().unwrap().as_buf();
                        [w, w, w]
                    } else {
                        [
                            layer.q_norm.as_ref().unwrap().as_buf(),
                            layer.k_norm.as_ref().unwrap().as_buf(),
                            layer.v_norm.as_ref().unwrap().as_buf(),
                        ]
                    };
                    let (x0, x1, x2) = (self.scratch.x_norm[0].as_buf(), self.scratch.x_norm[1].as_buf(), self.scratch.x_norm[2].as_buf());
                    let (n0, n1, n2) = (Some(self.scratch.norm_sq[0].as_buf()), Some(self.scratch.norm_sq[1].as_buf()), Some(self.scratch.norm_sq[2].as_buf()));
                    let (g0, g1, g2) = (Some(norms[0]), Some(norms[1]), Some(norms[2]));
                    if let KvConvWeights::Dynamic { k_proj: dk, v_proj: dv, .. } = &layer.kv_conv {
                        self.tape.project_multi_fused(
                            &[
                                (layer.q_proj,    x0, g0, n0, self.scratch.attn_q.as_buf()),
                                (layer.r_proj,    x0, g0, n0, self.scratch.attn_r.as_buf()),
                                (layer.gate_proj, x0, g0, n0, self.scratch.attn_gate.as_buf()),
                                (layer.sink_proj, x0, g0, n0, self.scratch.attn_sink.as_buf()),
                                (layer.k_proj,    x1, g1, n1, self.scratch.attn_k.as_buf()),
                                (*dk,             x1, g1, n1, self.scratch.dyn_kw.as_buf()),
                                (layer.v_proj,    x2, g2, n2, self.scratch.attn_v.as_buf()),
                                (*dv,             x2, g2, n2, self.scratch.dyn_vw.as_buf()),
                            ],
                            self.scratch.x_h.as_buf(),
                            self.scratch.x_sum.as_buf(),
                            count, eps, None,
                        );
                    } else {
                        self.tape.project_multi_fused(
                            &[
                                (layer.q_proj,    x0, g0, n0, self.scratch.attn_q.as_buf()),
                                (layer.r_proj,    x0, g0, n0, self.scratch.attn_r.as_buf()),
                                (layer.gate_proj, x0, g0, n0, self.scratch.attn_gate.as_buf()),
                                (layer.sink_proj, x0, g0, n0, self.scratch.attn_sink.as_buf()),
                                (layer.k_proj,    x1, g1, n1, self.scratch.attn_k.as_buf()),
                                (layer.v_proj,    x2, g2, n2, self.scratch.attn_v.as_buf()),
                            ],
                            self.scratch.x_h.as_buf(),
                            self.scratch.x_sum.as_buf(),
                            count, eps, None,
                        );
                    }
                    fused_attn_done = true;
                }
            }

            let xh = self.scratch.x_h.as_buf();
            let xs = self.scratch.x_sum.as_buf();
            if !fused_attn_done {
            // 2) Attention input Block AttentionResidual
            let n_mixed = if let Some(q_res) = &layer.attn_res_q {
                let nq_res = if layer.is_sliding { 1 } else { 3 };
                self.tape.attn_residual(
                    self.scratch.blocks.as_buf(),
                    Some(self.scratch.x_cur.as_buf()),
                    q_res.as_buf(),
                    self.scratch.mixed.as_buf(),
                    count,
                    h,
                    n_blocks,
                    nq_res,
                    self.cfg.attn_res_norm_values,
                    false,
                    1e-6,
                );
                nq_res
            } else {
                0
            };

            let src_for_part = |part: usize| -> OpsBuf {
                if n_mixed == 0 {
                    self.scratch.x_cur.as_buf()
                } else {
                    let idx = part.min(n_mixed - 1);
                    self.scratch.mixed.at(idx * block_bytes)
                }
            };

            // 3) Optional MessageControllers + Input RMSNorm(s)
            let (q_in_buf, k_in_buf, v_in_buf) = if layer.is_sliding && !has_messages {
                let norm_w = layer.input_norm.as_ref().unwrap().as_buf();
                self.tape.rms_norm(
                    src_for_part(0),
                    None,
                    Some(norm_w),
                    self.scratch.q_in.as_buf(),
                    count,
                    h,
                    eps,
                    0.0,
                );
                (
                    self.scratch.q_in.as_buf(),
                    self.scratch.q_in.as_buf(),
                    self.scratch.q_in.as_buf(),
                )
            } else {
                let dsts = [
                    self.scratch.q_in.as_buf(),
                    self.scratch.k_in.as_buf(),
                    self.scratch.v_in.as_buf(),
                ];
                let norms = if layer.is_sliding {
                    let w = layer.input_norm.as_ref().unwrap().as_buf();
                    [w, w, w]
                } else {
                    [
                        layer.q_norm.as_ref().unwrap().as_buf(),
                        layer.k_norm.as_ref().unwrap().as_buf(),
                        layer.v_norm.as_ref().unwrap().as_buf(),
                    ]
                };
                if has_messages {
                    let ctrls = layer.controllers.as_ref().unwrap();
                    for p in 0..3 {
                        self.tape.message_pair_norm(
                            src_for_part(p),
                            self.scratch.messages.at(p * block_bytes),
                            self.scratch.msg_pair[p].as_buf(),
                            count,
                            h,
                            eps,
                        );
                    }
                    for p in 0..3 {
                        self.tape.project(
                            ctrls[p].down,
                            self.scratch.msg_pair[p].as_buf(),
                            OpsBuf::NULL,
                            OpsBuf::NULL,
                            self.scratch.msg_hid[p].as_buf(),
                            count,
                            false,
                        );
                    }
                    let mut fused_all = count <= 8;
                    if fused_all {
                        for p in 0..3 {
                            let ok = matches!(
                                (ctrls[p].forget.bf16_dense_raw(), ctrls[p].gain.bf16_dense_raw()),
                                (Some((_, _, fr, fc)), Some((_, _, gr, gc)))
                                    if fr == h && gr == h && fc == gc && fc <= 128 && fc % 4 == 0
                            );
                            if !ok {
                                fused_all = false;
                                break;
                            }
                        }
                    }
                    if fused_all {
                        for p in 0..3 {
                            let (fb, fo, _, fc) = ctrls[p].forget.bf16_dense_raw().unwrap();
                            let (gb, go, _, _) = ctrls[p].gain.bf16_dense_raw().unwrap();
                            self.tape.message_gate_proj_apply(
                                src_for_part(p),
                                self.scratch.messages.at(p * block_bytes),
                                self.scratch.msg_hid[p].as_buf(),
                                OpsBuf::from_raw(fb, fo),
                                OpsBuf::from_raw(gb, go),
                                self.scratch.x_norm[p].as_buf(),
                                count,
                                h,
                                fc,
                            );
                        }
                    } else {
                        for p in 0..3 {
                            self.tape.project(
                                ctrls[p].forget,
                                self.scratch.msg_hid[p].as_buf(),
                                OpsBuf::NULL,
                                OpsBuf::NULL,
                                self.scratch.msg_forget[p].as_buf(),
                                count,
                                false,
                            );
                            self.tape.project(
                                ctrls[p].gain,
                                self.scratch.msg_hid[p].as_buf(),
                                OpsBuf::NULL,
                                OpsBuf::NULL,
                                self.scratch.msg_gain[p].as_buf(),
                                count,
                                false,
                            );
                        }
                        for p in 0..3 {
                            self.tape.message_gate_apply(
                                src_for_part(p),
                                self.scratch.messages.at(p * block_bytes),
                                self.scratch.msg_forget[p].as_buf(),
                                self.scratch.msg_gain[p].as_buf(),
                                self.scratch.x_norm[p].as_buf(),
                                count * h,
                            );
                        }
                    }
                    for p in 0..3 {
                        self.tape.rms_norm(
                            self.scratch.x_norm[p].as_buf(),
                            None,
                            Some(norms[p]),
                            dsts[p],
                            count,
                            h,
                            eps,
                            0.0,
                        );
                    }
                } else {
                    for p in 0..3 {
                        self.tape.rms_norm(
                            src_for_part(p),
                            None,
                            Some(norms[p]),
                            dsts[p],
                            count,
                            h,
                            eps,
                            0.0,
                        );
                    }
                }
                (dsts[0], dsts[1], dsts[2])
            };

            // 4) Q / R / Gate / Sink / K / V projections
            let same_qkv = layer.is_sliding && !has_messages;
            if use_nax {
                self.tape.prep_half_sum(q_in_buf, xh, xs, count, h);
            }
            if same_qkv {
                self.tape.project_multi(
                    &[
                        (layer.q_proj, self.scratch.attn_q.as_buf()),
                        (layer.r_proj, self.scratch.attn_r.as_buf()),
                        (layer.gate_proj, self.scratch.attn_gate.as_buf()),
                        (layer.sink_proj, self.scratch.attn_sink.as_buf()),
                        (layer.k_proj, self.scratch.attn_k.as_buf()),
                        (layer.v_proj, self.scratch.attn_v.as_buf()),
                    ],
                    q_in_buf,
                    xh,
                    xs,
                    count,
                    use_nax,
                );
            } else {
                self.tape.project_multi(
                    &[
                        (layer.q_proj, self.scratch.attn_q.as_buf()),
                        (layer.r_proj, self.scratch.attn_r.as_buf()),
                        (layer.gate_proj, self.scratch.attn_gate.as_buf()),
                        (layer.sink_proj, self.scratch.attn_sink.as_buf()),
                    ],
                    q_in_buf,
                    xh,
                    xs,
                    count,
                    use_nax,
                );

                if use_nax {
                    self.tape.prep_half_sum(k_in_buf, xh, xs, count, h);
                }
                if let KvConvWeights::Dynamic { k_proj, .. } = &layer.kv_conv {
                    self.tape.project_multi(
                        &[
                            (layer.k_proj, self.scratch.attn_k.as_buf()),
                            (*k_proj, self.scratch.dyn_kw.as_buf()),
                        ],
                        k_in_buf,
                        xh,
                        xs,
                        count,
                        use_nax,
                    );
                } else {
                    self.tape.project(layer.k_proj, k_in_buf, xh, xs, self.scratch.attn_k.as_buf(), count, use_nax);
                }

                if use_nax {
                    self.tape.prep_half_sum(v_in_buf, xh, xs, count, h);
                }
                if let KvConvWeights::Dynamic { v_proj, .. } = &layer.kv_conv {
                    self.tape.project_multi(
                        &[
                            (layer.v_proj, self.scratch.attn_v.as_buf()),
                            (*v_proj, self.scratch.dyn_vw.as_buf()),
                        ],
                        v_in_buf,
                        xh,
                        xs,
                        count,
                        use_nax,
                    );
                } else {
                    self.tape.project(layer.v_proj, v_in_buf, xh, xs, self.scratch.attn_v.as_buf(), count, use_nax);
                }
            }
            } // end !fused_attn_done

            let (lf, la) = if !layer.is_sliding && self.cfg.log_scaling_floor > 0.0 {
                (self.cfg.log_scaling_floor, self.cfg.log_scaling_alpha)
            } else {
                (0.0, 0.0)
            };
            let attn_p = OpsAttnParams {
                count: count as u32,
                base_pos: base_pos as u32,
                nq: layer.nq as u32,
                nk: layer.nk as u32,
                head_dim: layer.hd as u32,
                kv_cap: vc.kv_cap as u32,
                sliding: layer.sliding as u32,
                d_rel: self.cfg.d_rel as u32,
                rel_extent: layer.rel_extent as u32,
                has_sink: 1,
                has_gate: 1,
                kv_int8: u32::from(self.kv_int8),
                scale: (layer.hd as f32).sqrt().recip(),
                splits: SPLIT_K_PARTS,
                k_clip_thresh: self.cfg.qk_l2_clip,
                v_norm_eps: if self.cfg.use_value_norm { eps } else { 0.0 },
            };

            if decode1 && layer.hd <= 256 && self.cfg.d_rel <= 32 {
                // Fused decode wave: Q+R L2-clip (1 launch) runs CONCURRENTLY with fused K/V conv + clip + norm + KV write!
                self.tape.qr_clip_scale(
                    self.scratch.attn_q.as_buf(),
                    layer.q_scale.as_buf(),
                    self.scratch.attn_r.as_buf(),
                    layer.rel_scale.as_buf(),
                    1, layer.nq, layer.hd, self.cfg.d_rel, base_pos,
                    self.cfg.qk_l2_clip, self.cfg.rel_l2_clip, lf, la,
                );
                match &layer.kv_conv {
                    KvConvWeights::Static { k_w, v_w } => {
                        self.tape.kv_conv_write(
                            self.scratch.attn_k.as_buf(),
                            self.scratch.attn_v.as_buf(),
                            vc.k_cache.as_buf(),
                            vc.v_cache.as_buf(),
                            vc.k_scales.as_ref().map(OpsBuffer::as_buf),
                            vc.v_scales.as_ref().map(OpsBuffer::as_buf),
                            k_w.as_buf(),
                            v_w.as_buf(),
                            vc.convs[0].as_buf(),
                            vc.convs[1].as_buf(),
                            None,
                            None,
                            attn_p,
                        );
                    }
                    KvConvWeights::Dynamic { k_static, v_static, .. } => {
                        self.tape.kv_conv_write(
                            self.scratch.attn_k.as_buf(),
                            self.scratch.attn_v.as_buf(),
                            vc.k_cache.as_buf(),
                            vc.v_cache.as_buf(),
                            vc.k_scales.as_ref().map(OpsBuffer::as_buf),
                            vc.v_scales.as_ref().map(OpsBuffer::as_buf),
                            k_static.as_buf(),
                            v_static.as_buf(),
                            vc.convs[0].as_buf(),
                            vc.convs[1].as_buf(),
                            Some(self.scratch.dyn_kw.as_buf()),
                            Some(self.scratch.dyn_vw.as_buf()),
                            attn_p,
                        );
                    }
                }
            } else {
                let kv_ch = layer.nk * layer.hd;
                let (kh_opt, vh_opt) = if verify_mode {
                    let ch = &self.conv_hist[visit];
                    (Some(ch[0].as_buf()), Some(ch[1].as_buf()))
                } else {
                    (None, None)
                };
                match &layer.kv_conv {
                    KvConvWeights::Static { k_w, v_w } => {
                        self.tape.short_conv_with_hist(
                            self.scratch.attn_k.as_buf(),
                            k_w.as_buf(),
                            vc.convs[0].as_buf(),
                            None,
                            self.scratch.attn_k_conv.as_buf(),
                            kh_opt,
                            count,
                            kv_ch,
                            inv_s5,
                        );
                        self.tape.short_conv_with_hist(
                            self.scratch.attn_v.as_buf(),
                            v_w.as_buf(),
                            vc.convs[1].as_buf(),
                            None,
                            self.scratch.attn_v_conv.as_buf(),
                            vh_opt,
                            count,
                            kv_ch,
                            inv_s5,
                        );
                    }
                    KvConvWeights::Dynamic { k_static, v_static, .. } => {
                        self.tape.dyn_short_conv_with_hist(
                            self.scratch.attn_k.as_buf(),
                            k_static.as_buf(),
                            self.scratch.dyn_kw.as_buf(),
                            vc.convs[0].as_buf(),
                            self.scratch.attn_k_conv.as_buf(),
                            kh_opt,
                            count,
                            kv_ch,
                            layer.nk,
                            inv_s9,
                        );
                        self.tape.dyn_short_conv_with_hist(
                            self.scratch.attn_v.as_buf(),
                            v_static.as_buf(),
                            self.scratch.dyn_vw.as_buf(),
                            vc.convs[1].as_buf(),
                            self.scratch.attn_v_conv.as_buf(),
                            vh_opt,
                            count,
                            kv_ch,
                            layer.nk,
                            inv_s9,
                        );
                    }
                }
                if layer.hd <= 256 && self.cfg.d_rel <= 32 {
                    self.tape.qr_clip_scale(
                        self.scratch.attn_q.as_buf(),
                        layer.q_scale.as_buf(),
                        self.scratch.attn_r.as_buf(),
                        layer.rel_scale.as_buf(),
                        count,
                        layer.nq,
                        layer.hd,
                        self.cfg.d_rel,
                        base_pos,
                        self.cfg.qk_l2_clip,
                        self.cfg.rel_l2_clip,
                        lf,
                        la,
                    );
                } else {
                    self.tape.l2_clip_scale(
                        self.scratch.attn_q.as_buf(),
                        Some(layer.q_scale.as_buf()),
                        count,
                        layer.nq,
                        layer.hd,
                        base_pos,
                        self.cfg.qk_l2_clip,
                        eps,
                        lf,
                        la,
                    );
                    self.tape.l2_clip_scale(
                        self.scratch.attn_r.as_buf(),
                        Some(layer.rel_scale.as_buf()),
                        count,
                        layer.nq,
                        self.cfg.d_rel,
                        base_pos,
                        self.cfg.rel_l2_clip,
                        eps,
                        lf,
                        la,
                    );
                }
                self.tape.kv_write(
                    self.scratch.attn_k_conv.as_buf(),
                    self.scratch.attn_v_conv.as_buf(),
                    vc.k_cache.as_buf(),
                    vc.v_cache.as_buf(),
                    vc.k_scales.as_ref().map(OpsBuffer::as_buf),
                    vc.v_scales.as_ref().map(OpsBuffer::as_buf),
                    attn_p,
                );
            }

            self.tape.attn_flash(
                self.scratch.attn_q.as_buf(),
                vc.k_cache.as_buf(),
                vc.v_cache.as_buf(),
                vc.k_scales.as_ref().map(OpsBuffer::as_buf),
                vc.v_scales.as_ref().map(OpsBuffer::as_buf),
                Some(self.scratch.attn_r.as_buf()),
                Some(layer.rel_proj.as_buf()),
                Some(self.scratch.attn_sink.as_buf()),
                Some(self.scratch.attn_gate.as_buf()),
                self.scratch.attn_out.as_buf(),
                Some(self.scratch.part_ml.as_buf()),
                Some(self.scratch.part_o.as_buf()),
                attn_p,
            );

            // 7) Output projection + attn_sconv + block boundary append (ALL fused into 1 kernel on decode!)
            if decode1 && layer.fast_decode_o_proj {
                self.tape.project_affine4_conv(
                    layer.o_proj,
                    self.scratch.attn_out.as_buf(),
                    self.scratch.resid.as_buf(),
                    layer.attn_sconv_w.as_buf(),
                    vc.convs[2].as_buf(),
                    if layer.is_block_boundary { None } else { Some(self.scratch.x_cur.as_buf()) },
                    if layer.is_block_boundary {
                        Some((self.scratch.x_cur.as_buf(), self.scratch.blocks.at(n_blocks * block_bytes)))
                    } else {
                        None
                    },
                    inv_s5,
                );
                if layer.is_block_boundary {
                    n_blocks += 1;
                }
            } else {
                let q_dim = layer.nq * layer.hd;
                if use_nax {
                    self.tape.prep_half_sum(self.scratch.attn_out.as_buf(), xh, xs, count, q_dim);
                }
                self.tape.project(
                    layer.o_proj,
                    self.scratch.attn_out.as_buf(),
                    xh,
                    xs,
                    self.scratch.attn_proj_out.as_buf(),
                    count,
                    use_nax,
                );
                self.tape.short_conv_with_hist(
                    self.scratch.attn_proj_out.as_buf(),
                    layer.attn_sconv_w.as_buf(),
                    vc.convs[2].as_buf(),
                    if layer.is_block_boundary {
                        None
                    } else {
                        Some(self.scratch.x_cur.as_buf())
                    },
                    self.scratch.resid.as_buf(),
                    if verify_mode { Some(self.conv_hist[visit][2].as_buf()) } else { None },
                    count,
                    h,
                    inv_s5,
                );
                if layer.is_block_boundary {
                    self.tape.copy_buf(
                        self.scratch.x_cur.as_buf(),
                        self.scratch.blocks.at(n_blocks * block_bytes),
                        block_bytes,
                    );
                    n_blocks += 1;
                }
            }

            // 8) MLP input Block AttentionResidual + optional mlp MessageController + post_attention_layernorm
            //    + 9) Router projection
            let mut mlp_x_buf = self.scratch.mlp_in.as_buf();
            let mut mlp_fused_norm: Option<(OpsBuf, OpsBuf, f32)> = None;
            if decode_small && !has_messages {
                self.tape.attn_residual_norm(
                    self.scratch.blocks.as_buf(),
                    Some(self.scratch.resid.as_buf()),
                    layer.mlp_res_q.as_buf(),
                    &[self.scratch.mlp_in.as_buf()],
                    Some(&[layer.post_attn_norm.as_buf()]),
                    count, h, n_blocks,
                    self.cfg.attn_res_norm_values, false, 1e-6, eps,
                );
                self.tape.project(
                    layer.router_proj,
                    self.scratch.mlp_in.as_buf(),
                    OpsBuf::NULL, OpsBuf::NULL,
                    self.scratch.route_logits.as_buf(),
                    count, false,
                );
            } else if decode_small && has_messages && layer.fast_decode_ctrl && layer.fast_decode_router && all_resident {
                self.tape.attn_residual(
                    self.scratch.blocks.as_buf(),
                    Some(self.scratch.resid.as_buf()),
                    layer.mlp_res_q.as_buf(),
                    self.scratch.mlp_in.as_buf(),
                    count, h, n_blocks, 1,
                    self.cfg.attn_res_norm_values, false, 1e-6,
                );
                let ctrls = layer.controllers.as_ref().unwrap();
                let rank = self.cfg.loop_cfg.as_ref().unwrap().gate_rank;
                self.tape.msg_ctrl_down_batch(
                    &[(self.scratch.mlp_in.as_buf(), self.scratch.messages.at(3 * block_bytes), ctrls[3].down, self.scratch.msg_hid[0].as_buf(), Some(self.scratch.norm_sq[0].as_buf()))],
                    count, h, rank, eps,
                );
                self.tape.msg_gate_batch(
                    &[(self.scratch.mlp_in.as_buf(), self.scratch.messages.at(3 * block_bytes), self.scratch.msg_hid[0].as_buf(), ctrls[3].forget, ctrls[3].gain, self.scratch.x_norm[0].as_buf(), Some(self.scratch.norm_sq[0].as_buf()))],
                    count, h, rank,
                );
                mlp_x_buf = self.scratch.x_norm[0].as_buf();
                mlp_fused_norm = Some((layer.post_attn_norm.as_buf(), self.scratch.norm_sq[0].as_buf(), eps));
                self.tape.project_bf16_norm(
                    layer.router_proj,
                    mlp_x_buf,
                    layer.post_attn_norm.as_buf(),
                    self.scratch.norm_sq[0].as_buf(),
                    self.scratch.route_logits.as_buf(),
                    count, eps,
                );
            } else {
                self.tape.attn_residual(
                    self.scratch.blocks.as_buf(),
                    Some(self.scratch.resid.as_buf()),
                    layer.mlp_res_q.as_buf(),
                    self.scratch.mlp_in.as_buf(),
                    count, h, n_blocks, 1,
                    self.cfg.attn_res_norm_values, false, 1e-6,
                );
                let mlp_pre_norm = if has_messages {
                    let ctrls = layer.controllers.as_ref().unwrap();
                    Self::encode_controller(
                        &mut self.tape,
                        &ctrls[3],
                        self.scratch.mlp_in.as_buf(),
                        self.scratch.messages.at(3 * block_bytes),
                        self.scratch.x_norm[0].as_buf(),
                        self.scratch.msg_pair[0].as_buf(),
                        self.scratch.msg_hid[0].as_buf(),
                        self.scratch.msg_forget[0].as_buf(),
                        self.scratch.msg_gain[0].as_buf(),
                        count, h, eps,
                    );
                    self.scratch.x_norm[0].as_buf()
                } else {
                    self.scratch.mlp_in.as_buf()
                };
                self.tape.rms_norm(
                    mlp_pre_norm, None, Some(layer.post_attn_norm.as_buf()),
                    self.scratch.mlp_in.as_buf(), count, h, eps, 0.0,
                );
                self.tape.project(
                    layer.router_proj,
                    self.scratch.mlp_in.as_buf(),
                    OpsBuf::NULL, OpsBuf::NULL,
                    self.scratch.route_logits.as_buf(),
                    count, false,
                );
            }

            let fuse_route_into_moe = all_resident
                && count == 1
                && self.cfg.top_k <= 8
                && self.cfg.n_experts <= 128;

            if !fuse_route_into_moe {
                self.tape.moe_route(
                    self.scratch.route_logits.as_buf(),
                    layer.router_bias.as_ref().map(OpsBuffer::as_buf),
                    self.scratch.top_ids.as_buf(),
                    self.scratch.top_wts.as_buf(),
                    OpsRouteParams {
                        count: count as u32,
                        n_experts: self.cfg.n_experts as u32,
                        top_k: self.cfg.top_k as u32,
                        use_sigmoid: 1,
                        has_bias: u32::from(layer.router_bias.is_some()),
                        route_scale: self.cfg.route_scale,
                    },
                );
            }

            let moe_p = OpsMoeParams {
                count: count as u32,
                top_k: self.cfg.top_k as u32,
                hidden: h as u32,
                inter: self.cfg.inter as u32,
                fmt: layer.moe_fmt,
                act_mode: 1,
                gate_cap: self.cfg.gate_softcap,
                up_cap: self.cfg.up_softcap,
                n_experts: self.cfg.n_experts as u32,
                fixed_buckets: 0,
                tile_m: 0,
                fuse_flags: 0,
                norm_eps: eps,
                conv_inv_scale: inv_s5,
                pad0: 0,
                pad1: 0,
            };

            if all_resident {
                if count > 8 {
                    let n_slots = count * self.cfg.top_k;
                    let max_bkts = (self.cfg.n_experts + n_slots / 8 + 1).min(n_slots);
                    self.tape.moe_run(
                        mlp_x_buf,
                        self.scratch.top_ids.as_buf(),
                        self.scratch.top_wts.as_buf(),
                        self.scratch.moe_planes[li].as_buf(),
                        self.scratch.moe_mid.as_buf(),
                        Some(self.scratch.moe_slot_out.as_buf()),
                        self.scratch.mlp_out.as_buf(),
                        Some(self.scratch.moe_sorted.as_buf()),
                        Some(self.scratch.moe_buckets.as_buf()),
                        Some(self.scratch.moe_bucket_meta.as_buf()),
                        max_bkts,
                        moe_p,
                    );
                    if verify_mode {
                        self.tape.conv_hist(
                            vc.convs[3].as_buf(),
                            Some(self.scratch.mlp_out.as_buf()),
                            self.conv_hist[visit][3].as_buf(),
                            count,
                            h,
                            false,
                        );
                    }
                    self.tape.short_conv(
                        self.scratch.mlp_out.as_buf(),
                        layer.mlp_sconv_w.as_buf(),
                        vc.convs[3].as_buf(),
                        Some(self.scratch.resid.as_buf()),
                        self.scratch.x_cur.as_buf(),
                        count,
                        h,
                        inv_s5,
                    );
                } else if count == 1 && self.cfg.top_k <= 8 {
                    // Single-token resident MoE with fused optional RMSNorm + fused router + fused mlp_sconv + resid add!
                    self.tape.moe_run_decode_fused(
                        mlp_x_buf,
                        self.scratch.top_ids.as_buf(),
                        self.scratch.top_wts.as_buf(),
                        self.scratch.moe_planes[li].as_buf(),
                        self.scratch.moe_mid.as_buf(),
                        self.scratch.x_cur.as_buf(),
                        mlp_fused_norm,
                        if fuse_route_into_moe {
                            Some((
                                self.scratch.route_logits.as_buf(),
                                layer.router_bias.as_ref().map(OpsBuffer::as_buf),
                                self.cfg.route_scale,
                            ))
                        } else {
                            None
                        },
                        Some((layer.mlp_sconv_w.as_buf(), vc.convs[3].as_buf(), Some(self.scratch.resid.as_buf()), inv_s5)),
                        moe_p,
                    );
                } else {
                    // Grouped small-batch (count = 2..=8) resident MoE: reads each UNIQUE routed expert ONCE
                    // across up to 4 tokens/bucket (tile_m=4), 16-lane NVFP4 coalescing, FP32 butterfly combine,
                    // AND fused static k=4 mlp_sconv + resid + conv_hist save (0 ShortConv / ConvHist launches)!
                    let n_slots = count * self.cfg.top_k;
                    let max_bkts = n_slots;
                    self.tape.moe_run_grouped_small(
                        mlp_x_buf,
                        self.scratch.moe_x_h.as_buf(),
                        mlp_fused_norm.map(|(g, _, e)| (g, e)),
                        Some((
                            layer.mlp_sconv_w.as_buf(),
                            vc.convs[3].as_buf(),
                            Some(self.scratch.resid.as_buf()),
                            if verify_mode { Some(self.conv_hist[visit][3].as_buf()) } else { None },
                            inv_s5,
                        )),
                        self.scratch.top_ids.as_buf(),
                        self.scratch.top_wts.as_buf(),
                        self.scratch.moe_planes[li].as_buf(),
                        self.scratch.moe_mid.as_buf(),
                        self.scratch.moe_slot_out.as_buf(),
                        self.scratch.x_cur.as_buf(),
                        self.scratch.moe_sorted.as_buf(),
                        self.scratch.moe_buckets.as_buf(),
                        Some(self.scratch.moe_bucket_meta.as_buf()),
                        max_bkts,
                        moe_p,
                    );
                }
            } else {
                // Flush up through routing so we load ONLY the exact selected experts (0 B swap!)
                // and build grouped expert buckets for fast multi-token prefill.
                self.tape.execute(gpu, &[])?;
                self.tape.clear();

                let n_slots = count * self.cfg.top_k;
                let top_ids_slice = self.scratch.top_ids.as_slice::<u32>(n_slots);
                let mut counts = vec![0u32; self.cfg.n_experts];
                let mut unique = Vec::new();
                for &eid in top_ids_slice {
                    let e = eid as usize;
                    if e < self.cfg.n_experts {
                        if counts[e] == 0 {
                            unique.push(eid);
                        }
                        counts[e] += 1;
                    }
                }
                let hot: Vec<u32> = unique.iter().copied().filter(|&e| counts[e as usize] >= 4).collect();

                let slabs = if let Some(loc) = &layer.local_experts {
                    self.scratch.moe_planes[li]
                        .as_mut_slice::<OpsMoePlanePtr>(self.cfg.n_experts)
                        .copy_from_slice(&loc.planes);
                    loc.slabs.clone()
                } else {
                    let (addrs, slabs) = c.ensure_experts_resident_vec(
                        &layer.switch_names,
                        self.cfg.n_experts,
                        &unique,
                        &hot,
                        layer.plane_bytes,
                    )?;
                    let dst = self.scratch.moe_planes[li]
                        .as_mut_slice::<OpsMoePlanePtr>(self.cfg.n_experts);
                    for &eid_u32 in &unique {
                        let eid = eid_u32 as usize;
                        dst[eid] = OpsMoePlanePtr {
                            gate_addr: addrs[eid][0],
                            up_addr: addrs[eid][1],
                            down_addr: addrs[eid][2],
                            gate_scale2: layer.scales2[0][eid],
                            up_scale2: layer.scales2[1][eid],
                            down_scale2: layer.scales2[2][eid],
                            pad: 0,
                        };
                    }
                    slabs
                };

                if count > 1 {
                    build_moe_buckets(
                        top_ids_slice,
                        self.cfg.n_experts,
                        &mut self.sorted_scratch,
                        &mut self.buckets_scratch,
                    );
                    self.scratch
                        .moe_sorted
                        .as_mut_slice::<u32>(self.sorted_scratch.len())
                        .copy_from_slice(&self.sorted_scratch);
                    self.scratch
                        .moe_buckets
                        .as_mut_slice::<OpsMoeBucket>(self.buckets_scratch.len())
                        .copy_from_slice(&self.buckets_scratch);
                    let mut moe_p_host = moe_p;
                    moe_p_host.fixed_buckets = self.buckets_scratch.len() as u32;
                    if count <= 8 {
                        self.tape.moe_run_grouped_small(
                            mlp_x_buf,
                            self.scratch.moe_x_h.as_buf(),
                            None,
                            Some((
                                layer.mlp_sconv_w.as_buf(),
                                vc.convs[3].as_buf(),
                                Some(self.scratch.resid.as_buf()),
                                if verify_mode { Some(self.conv_hist[visit][3].as_buf()) } else { None },
                                inv_s5,
                            )),
                            self.scratch.top_ids.as_buf(),
                            self.scratch.top_wts.as_buf(),
                            self.scratch.moe_planes[li].as_buf(),
                            self.scratch.moe_mid.as_buf(),
                            self.scratch.moe_slot_out.as_buf(),
                            self.scratch.x_cur.as_buf(),
                            self.scratch.moe_sorted.as_buf(),
                            self.scratch.moe_buckets.as_buf(),
                            None,
                            self.buckets_scratch.len(),
                            moe_p_host,
                        );
                    } else {
                        self.tape.moe_run(
                            mlp_x_buf,
                            self.scratch.top_ids.as_buf(),
                            self.scratch.top_wts.as_buf(),
                            self.scratch.moe_planes[li].as_buf(),
                            self.scratch.moe_mid.as_buf(),
                            Some(self.scratch.moe_slot_out.as_buf()),
                            self.scratch.mlp_out.as_buf(),
                            Some(self.scratch.moe_sorted.as_buf()),
                            Some(self.scratch.moe_buckets.as_buf()),
                            None,
                            self.buckets_scratch.len(),
                            moe_p_host,
                        );
                        self.tape.short_conv_with_hist(
                            self.scratch.mlp_out.as_buf(),
                            layer.mlp_sconv_w.as_buf(),
                            vc.convs[3].as_buf(),
                            Some(self.scratch.resid.as_buf()),
                            self.scratch.x_cur.as_buf(),
                            if verify_mode { Some(self.conv_hist[visit][3].as_buf()) } else { None },
                            count,
                            h,
                            inv_s5,
                        );
                    }
                } else if self.cfg.top_k <= 8 {
                    self.tape.moe_run_decode_fused(
                        mlp_x_buf,
                        self.scratch.top_ids.as_buf(),
                        self.scratch.top_wts.as_buf(),
                        self.scratch.moe_planes[li].as_buf(),
                        self.scratch.moe_mid.as_buf(),
                        self.scratch.x_cur.as_buf(),
                        mlp_fused_norm,
                        None,
                        Some((layer.mlp_sconv_w.as_buf(), vc.convs[3].as_buf(), Some(self.scratch.resid.as_buf()), inv_s5)),
                        moe_p,
                    );
                } else {
                    self.tape.moe_run(
                        mlp_x_buf,
                        self.scratch.top_ids.as_buf(),
                        self.scratch.top_wts.as_buf(),
                        self.scratch.moe_planes[li].as_buf(),
                        self.scratch.moe_mid.as_buf(),
                        None,
                        self.scratch.mlp_out.as_buf(),
                        None,
                        None,
                        None,
                        0,
                        moe_p,
                    );
                    self.tape.short_conv(
                        self.scratch.mlp_out.as_buf(),
                        layer.mlp_sconv_w.as_buf(),
                        vc.convs[3].as_buf(),
                        Some(self.scratch.resid.as_buf()),
                        self.scratch.x_cur.as_buf(),
                        count,
                        h,
                        inv_s5,
                    );
                }
                self.tape.execute(gpu, &slabs)?;
                self.tape.clear();
                continue;
            }
        }

        let n_tiles = (self.cfg.unpadded_vocab + 511) / 512;
        if let Some(taps_buf) = taps_buf_opt {
            // Capture final post-norm hidden state for ALL `count` tokens into tap `n_visits`
            let final_ti = tap_ids
                .iter()
                .position(|&v| v == n_visits)
                .unwrap_or(tap_ids.len() - 1);
            let final_all = taps_buf.at(final_ti * block_bytes);
            self.tape.attn_residual(
                self.scratch.blocks.as_buf(),
                Some(self.scratch.x_cur.as_buf()),
                self.final_res_q.as_buf(),
                self.scratch.mlp_in.as_buf(),
                count,
                h,
                n_blocks,
                1,
                self.cfg.attn_res_norm_values,
                false,
                1e-6,
            );
            self.tape.rms_norm(
                self.scratch.mlp_in.as_buf(),
                None,
                Some(self.final_norm.as_buf()),
                final_all,
                count,
                h,
                eps,
                0.0,
            );
            match mode {
                ChunkMode::VerifyAll => {
                    self.tape.lm_head_batch(
                        self.lm_head,
                        final_all,
                        self.scratch.x_h.as_buf(),
                        self.scratch.x_sum.as_buf(),
                        Some(self.scratch.win_ids.as_buf()),
                        Some(self.scratch.win_vals.as_buf()),
                        None,
                        self.scratch.logits.as_buf(),
                        count,
                        h,
                        self.cfg.vocab,
                        self.cfg.unpadded_vocab,
                        false,
                        self.cfg.final_logit_softcap,
                        n_tiles,
                    );
                }
                ChunkMode::EmitLast { need_logits } => {
                    let last_normed = final_all.at((count - 1) * h * 4);
                    if need_logits {
                        self.tape.project(
                            self.lm_head,
                            last_normed,
                            OpsBuf::NULL,
                            OpsBuf::NULL,
                            self.scratch.logits.as_buf(),
                            1,
                            false,
                        );
                        self.tape.logit_softcap_greedy(
                            self.scratch.logits.as_buf(),
                            self.scratch.win_ids.as_buf(),
                            self.scratch.win_vals.as_buf(),
                            self.cfg.vocab,
                            self.cfg.unpadded_vocab,
                            self.cfg.final_logit_softcap,
                        );
                    } else {
                        self.tape.lm_head_greedy(
                            self.lm_head,
                            last_normed,
                            self.scratch.win_ids.as_buf(),
                            self.scratch.win_vals.as_buf(),
                            self.scratch.logits.as_buf(),
                            self.cfg.vocab,
                            self.cfg.unpadded_vocab,
                            self.cfg.final_logit_softcap,
                        );
                    }
                    self.dspark.as_mut().unwrap().encode_ingest(
                        &mut self.tape,
                        taps_buf,
                        base_pos,
                        count,
                        count,
                        true,
                    );
                }
                ChunkMode::Advance => {
                    self.dspark.as_mut().unwrap().encode_ingest(
                        &mut self.tape,
                        taps_buf,
                        base_pos,
                        count,
                        count,
                        true,
                    );
                }
            }
        } else {
            match mode {
                ChunkMode::Advance => {}
                ChunkMode::VerifyAll => {
                    self.tape.attn_residual(
                        self.scratch.blocks.as_buf(),
                        Some(self.scratch.x_cur.as_buf()),
                        self.final_res_q.as_buf(),
                        self.scratch.mlp_in.as_buf(),
                        count,
                        h,
                        n_blocks,
                        1,
                        self.cfg.attn_res_norm_values,
                        false,
                        1e-6,
                    );
                    self.tape.rms_norm(
                        self.scratch.mlp_in.as_buf(),
                        None,
                        Some(self.final_norm.as_buf()),
                        self.scratch.x_norm[0].as_buf(),
                        count,
                        h,
                        eps,
                        0.0,
                    );
                    self.tape.lm_head_batch(
                        self.lm_head,
                        self.scratch.x_norm[0].as_buf(),
                        self.scratch.x_h.as_buf(),
                        self.scratch.x_sum.as_buf(),
                        Some(self.scratch.win_ids.as_buf()),
                        Some(self.scratch.win_vals.as_buf()),
                        None,
                        self.scratch.logits.as_buf(),
                        count,
                        h,
                        self.cfg.vocab,
                        self.cfg.unpadded_vocab,
                        false,
                        self.cfg.final_logit_softcap,
                        n_tiles,
                    );
                }
                ChunkMode::EmitLast { need_logits } => {
                    // Final Block AttentionResidual + final RMSNorm (fused on decode!) + lm_head (last token only)
                    if count == 1 && (h & 3) == 0 {
                        self.tape.attn_residual_norm(
                            self.scratch.blocks.as_buf(),
                            Some(self.scratch.x_cur.as_buf()),
                            self.final_res_q.as_buf(),
                            &[self.scratch.x_norm[0].as_buf()],
                            Some(&[self.final_norm.as_buf()]),
                            1, h, n_blocks,
                            self.cfg.attn_res_norm_values, false, 1e-6, eps,
                        );
                    } else {
                        self.tape.attn_residual(
                            self.scratch.blocks.as_buf(),
                            Some(self.scratch.x_cur.as_buf()),
                            self.final_res_q.as_buf(),
                            self.scratch.mlp_in.as_buf(),
                            count, h, n_blocks, 1,
                            self.cfg.attn_res_norm_values, false, 1e-6,
                        );
                        let last_off = (count - 1) * h * 4;
                        self.tape.rms_norm(
                            self.scratch.mlp_in.at(last_off),
                            None,
                            Some(self.final_norm.as_buf()),
                            self.scratch.x_norm[0].as_buf(),
                            1, h, eps, 0.0,
                        );
                    }
                    if need_logits {
                        self.tape.project(
                            self.lm_head,
                            self.scratch.x_norm[0].as_buf(),
                            OpsBuf::NULL,
                            OpsBuf::NULL,
                            self.scratch.logits.as_buf(),
                            1,
                            false,
                        );
                        self.tape.logit_softcap_greedy(
                            self.scratch.logits.as_buf(),
                            self.scratch.win_ids.as_buf(),
                            self.scratch.win_vals.as_buf(),
                            self.cfg.vocab,
                            self.cfg.unpadded_vocab,
                            self.cfg.final_logit_softcap,
                        );
                    } else {
                        self.tape.lm_head_greedy(
                            self.lm_head,
                            self.scratch.x_norm[0].as_buf(),
                            self.scratch.win_ids.as_buf(),
                            self.scratch.win_vals.as_buf(),
                            self.scratch.logits.as_buf(),
                            self.cfg.vocab,
                            self.cfg.unpadded_vocab,
                            self.cfg.final_logit_softcap,
                        );
                    }
                }
            }
        }

        self.tape.execute(gpu, if all_resident { &self.cached_resident_slabs } else { &[] })?;
        self.tape.clear();

        if mode == ChunkMode::Advance {
            return Ok((Vec::new(), Vec::new()));
        }

        let n_rows = if verify_mode { count } else { 1 };
        let wids = self.scratch.win_ids.as_slice::<u32>(n_rows * n_tiles);
        let wvals = self.scratch.win_vals.as_slice::<f32>(n_rows * n_tiles);
        let mut winners = Vec::with_capacity(n_rows);
        for row in 0..n_rows {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0u32;
            let r_off = row * n_tiles;
            for (&id, &v) in wids[r_off..r_off + n_tiles]
                .iter()
                .zip(wvals[r_off..r_off + n_tiles].iter())
            {
                if v > best_v || (v == best_v && id < best_i) {
                    best_v = v;
                    best_i = id;
                }
            }
            winners.push(best_i);
        }
        let logits = if matches!(mode, ChunkMode::EmitLast { need_logits: true }) {
            self.scratch.logits.as_slice::<f32>(self.cfg.unpadded_vocab).to_vec()
        } else {
            Vec::new()
        };
        Ok((logits, winners))
    }

    pub(crate) fn snapshot_prompt(&mut self, c: &Checkpoint, pos: usize) -> Option<Inkling2PromptSnap> {
        let gpu = c.gpu().ok()?;
        self.flush_pending_mtp(gpu).ok()?;
        let mut ptrs = Vec::with_capacity(self.visits.len() * 8 + 16);
        let mut kv_caps = Vec::with_capacity(self.visits.len());
        for vc in &self.visits {
            kv_caps.push(vc.kv_cap);
            vc.raw_ptrs(&mut ptrs);
        }
        let (dspark_ctx_pos, dspark_kv_caps) = if let Some(ds) = &self.dspark {
            ds.raw_ptrs(&mut ptrs);
            (Some(ds.ctx_pos), ds.kv_caps())
        } else {
            (None, Vec::new())
        };
        let bufs = gpu.clone_buffers(&ptrs)?;
        Some(Inkling2PromptSnap { pos, kv_caps, dspark_ctx_pos, dspark_kv_caps, bufs })
    }

    pub(crate) fn restore_prompt_snapshot(&mut self, c: &Checkpoint, snap: &Inkling2PromptSnap) -> bool {
        let Ok(gpu) = c.gpu() else { return false };
        self.pending_mtp_commit = None;
        if snap.kv_caps.len() != self.visits.len() {
            return false;
        }
        for (vc, &cap) in self.visits.iter_mut().zip(&snap.kv_caps) {
            if vc.kv_cap != cap {
                if vc.ensure_cap(gpu, cap, 0).is_err() || vc.kv_cap != cap {
                    return false;
                }
            }
        }
        if let Some(dpos) = snap.dspark_ctx_pos {
            if self.dspark.is_none() && self.enable_mtp(c).is_err() {
                return false;
            }
            let Some(ds) = &mut self.dspark else { return false };
            if !ds.ensure_caps_for_restore(gpu, &snap.dspark_kv_caps) {
                return false;
            }
            ds.ctx_pos = dpos;
        } else if self.dspark.is_some() {
            return false;
        }
        let mut ptrs = Vec::with_capacity(self.visits.len() * 8 + 16);
        for vc in &self.visits {
            vc.raw_ptrs(&mut ptrs);
        }
        if let Some(ds) = &self.dspark {
            ds.raw_ptrs(&mut ptrs);
        }
        gpu.restore_buffers(&snap.bufs, &ptrs)
    }

    pub(crate) fn clone_live(&mut self, c: &Checkpoint, pos: usize) -> Option<Self> {
        if pos == 0 {
            return None;
        }
        let gpu = c.gpu().ok()?;
        self.flush_pending_mtp(gpu).ok()?;
        let mut cloned = Self::new(c).ok()?;
        cloned.set_context_limit(self.limit);
        for (dst, src) in cloned.visits.iter_mut().zip(&self.visits) {
            if dst.kv_cap < src.kv_cap && dst.ensure_cap(gpu, src.kv_cap, 0).is_err() {
                return None;
            }
        }
        if let Some(src_ds) = &self.dspark {
            let mut dst_ds = DsparkSession::new(Rc::clone(src_ds.model()), gpu, self.kv_int8).ok()?;
            if !dst_ds.ensure_caps_for_restore(gpu, &src_ds.kv_caps()) {
                return None;
            }
            dst_ds.ctx_pos = src_ds.ctx_pos;
            let n_taps = dst_ds.target_layer_ids().len();
            cloned.taps = Some(
                OpsBuffer::new(gpu, n_taps * cloned.scratch.cap * cloned.cfg.hidden * 4, false).ok()?,
            );
            cloned.ensure_conv_hist(gpu).ok()?;
            cloned.dspark = Some(dst_ds);
            cloned.mtp_active = self.mtp_active;
        }
        let mut src_ptrs = Vec::with_capacity(self.visits.len() * 8 + 16);
        let mut dst_ptrs = Vec::with_capacity(self.visits.len() * 8 + 16);
        for vc in &self.visits {
            vc.raw_ptrs(&mut src_ptrs);
        }
        if let Some(ds) = &self.dspark {
            ds.raw_ptrs(&mut src_ptrs);
        }
        for vc in &cloned.visits {
            vc.raw_ptrs(&mut dst_ptrs);
        }
        if let Some(ds) = &cloned.dspark {
            ds.raw_ptrs(&mut dst_ptrs);
        }
        let snap = gpu.clone_buffers(&src_ptrs)?;
        if !gpu.restore_buffers(&snap, &dst_ptrs) {
            return None;
        }
        Some(cloned)
    }
}
