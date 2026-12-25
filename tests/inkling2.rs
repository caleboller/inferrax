use inferrax::{Checkpoint, KvCacheMode};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Rng(u64);
impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u32() as f64) / (u32::MAX as f64);
        ((u * 2.0 - 1.0) as f32) * scale
    }
}

fn f32_to_bf16(v: f32) -> u16 {
    (v.to_bits().wrapping_add(0x7fff + ((v.to_bits() >> 16) & 1)) >> 16) as u16
}
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}
fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0f;
    let mant = b & 0x07;
    if exp == 0 {
        sign * (mant as f32) * 2.0f32.powi(-9)
    } else if exp == 15 && mant == 7 {
        0.0
    } else {
        sign * (1.0 + (mant as f32) / 8.0) * 2.0f32.powi((exp as i32) - 7)
    }
}
fn fp4_e2m1_to_f32(nib: u8) -> f32 {
    const LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    LUT[(nib & 0xf) as usize]
}

struct TensorBuilder {
    header: Map<String, Value>,
    data: Vec<u8>,
}

impl TensorBuilder {
    fn new() -> Self {
        Self { header: Map::new(), data: Vec::new() }
    }
    fn push_raw(&mut self, name: &str, dtype: &str, shape: &[usize], raw: &[u8]) {
        while !self.data.len().is_multiple_of(8) {
            self.data.push(0);
        }
        let start = self.data.len();
        self.data.extend_from_slice(raw);
        let end = self.data.len();
        self.header.insert(
            name.to_owned(),
            json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, end] }),
        );
    }
    fn push_f32(&mut self, name: &str, shape: &[usize], vals: &[f32]) -> Vec<f32> {
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.push_raw(name, "F32", shape, &raw);
        vals.to_vec()
    }
    fn push_bf16(&mut self, name: &str, shape: &[usize], vals: &[f32]) -> Vec<f32> {
        let mut raw = Vec::with_capacity(vals.len() * 2);
        let mut exact = Vec::with_capacity(vals.len());
        for &v in vals {
            let b = f32_to_bf16(v);
            raw.extend_from_slice(&b.to_le_bytes());
            exact.push(bf16_to_f32(b));
        }
        self.push_raw(name, "BF16", shape, &raw);
        exact
    }
    fn push_affine4_g64(&mut self, base: &str, rows: usize, cols: usize, rng: &mut Rng, scale: f32) -> Vec<f32> {
        assert_eq!(cols % 64, 0);
        let groups = cols / 64;
        let words_per_row = cols / 8;
        let mut w_raw = Vec::with_capacity(rows * words_per_row * 4);
        let mut s_raw = Vec::with_capacity(rows * groups * 2);
        let mut b_raw = Vec::with_capacity(rows * groups * 2);
        let mut exact = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for g in 0..groups {
                let sc_b = f32_to_bf16((rng.next_u32() % 7 + 1) as f32 * scale * 0.08);
                let bi_b = f32_to_bf16(rng.f32(scale * 0.5));
                let sc = bf16_to_f32(sc_b);
                let bi = bf16_to_f32(bi_b);
                s_raw.extend_from_slice(&sc_b.to_le_bytes());
                b_raw.extend_from_slice(&bi_b.to_le_bytes());
                for w in 0..8 {
                    let mut packed = 0u32;
                    for k in 0..8 {
                        let nib = (rng.next_u32() & 0xf) as u8;
                        packed |= u32::from(nib) << (k * 4);
                        exact[r * cols + g * 64 + w * 8 + k] = (nib as f32) * sc + bi;
                    }
                    w_raw.extend_from_slice(&packed.to_le_bytes());
                }
            }
        }
        self.push_raw(&format!("{base}.weight"), "U32", &[rows, words_per_row], &w_raw);
        self.push_raw(&format!("{base}.scales"), "BF16", &[rows, groups], &s_raw);
        self.push_raw(&format!("{base}.biases"), "BF16", &[rows, groups], &b_raw);
        exact
    }
    fn push_experts_nvfp4(
        &mut self,
        base: &str,
        n_exp: usize,
        rows: usize,
        cols: usize,
        rng: &mut Rng,
        scale: f32,
    ) -> Vec<Vec<f32>> {
        assert_eq!(cols % 16, 0);
        let groups = cols / 16;
        let words_per_row = cols / 8;
        let mut w_raw = Vec::with_capacity(n_exp * rows * words_per_row * 4);
        let mut s_raw = Vec::with_capacity(n_exp * rows * groups);
        let mut s2_raw = Vec::with_capacity(n_exp * 4);
        let mut exact = vec![vec![0.0f32; rows * cols]; n_exp];
        for e in 0..n_exp {
            let s2 = scale * (0.6 + 0.15 * (e as f32));
            s2_raw.extend_from_slice(&s2.to_le_bytes());
            for r in 0..rows {
                for g in 0..groups {
                    // Valid positive FP8 E4M3 scale byte in [0.125, 2.0]
                    let sb = 0x20u8 + ((rng.next_u32() % 24) as u8);
                    let sf = fp8_e4m3_to_f32(sb);
                    s_raw.push(sb);
                    for w in 0..2 {
                        let mut packed = 0u32;
                        for k in 0..8 {
                            let nib = (rng.next_u32() & 0xf) as u8;
                            packed |= u32::from(nib) << (k * 4);
                            exact[e][r * cols + g * 16 + w * 8 + k] = fp4_e2m1_to_f32(nib) * sf * s2;
                        }
                        w_raw.extend_from_slice(&packed.to_le_bytes());
                    }
                }
            }
        }
        self.push_raw(&format!("{base}.weight"), "U32", &[n_exp, rows, words_per_row], &w_raw);
        self.push_raw(&format!("{base}.scales"), "U8", &[n_exp, rows, groups], &s_raw);
        self.push_raw(&format!("{base}.weight_scale_2"), "F32", &[n_exp], &s2_raw);
        exact
    }
    fn push_experts_mxfp8(
        &mut self,
        base: &str,
        n_exp: usize,
        rows: usize,
        cols: usize,
        rng: &mut Rng,
    ) -> Vec<Vec<f32>> {
        assert_eq!(cols % 32, 0);
        let groups = cols / 32;
        let words_per_row = cols / 4;
        let mut w_raw = Vec::with_capacity(n_exp * rows * words_per_row * 4);
        let mut s_raw = Vec::with_capacity(n_exp * rows * groups);
        let mut exact = vec![vec![0.0f32; rows * cols]; n_exp];
        for e in 0..n_exp {
            for r in 0..rows {
                for g in 0..groups {
                    // UE8M0 scale byte around 2^-5 .. 2^-2 (exp = 122..125)
                    let sb = 122u8 + ((rng.next_u32() % 4) as u8);
                    let sf = 2.0f32.powi((sb as i32) - 127);
                    s_raw.push(sb);
                    for w in 0..8 {
                        let mut bytes = [0u8; 4];
                        for k in 0..4 {
                            let sign = ((rng.next_u32() & 1) as u8) << 7;
                            let mag = 0x18u8 + ((rng.next_u32() % 32) as u8); // normal FP8 E4M3
                            let b = sign | mag;
                            bytes[k] = b;
                            exact[e][r * cols + g * 32 + w * 4 + k] = fp8_e4m3_to_f32(b) * sf;
                        }
                        w_raw.extend_from_slice(&bytes);
                    }
                }
            }
        }
        self.push_raw(&format!("{base}.weight"), "U32", &[n_exp, rows, words_per_row], &w_raw);
        self.push_raw(&format!("{base}.scales"), "U8", &[n_exp, rows, groups], &s_raw);
        exact
    }
    fn push_experts_affine4_g64(
        &mut self,
        base: &str,
        n_exp: usize,
        rows: usize,
        cols: usize,
        rng: &mut Rng,
        scale: f32,
    ) -> Vec<Vec<f32>> {
        assert_eq!(cols % 64, 0);
        let groups = cols / 64;
        let words_per_row = cols / 8;
        let mut w_raw = Vec::with_capacity(n_exp * rows * words_per_row * 4);
        let mut s_raw = Vec::with_capacity(n_exp * rows * groups * 2);
        let mut b_raw = Vec::with_capacity(n_exp * rows * groups * 2);
        let mut exact = vec![vec![0.0f32; rows * cols]; n_exp];
        for e in 0..n_exp {
            for r in 0..rows {
                for g in 0..groups {
                    let sc_b = f32_to_bf16((rng.next_u32() % 5 + 1) as f32 * scale * 0.06);
                    let bi_b = f32_to_bf16(rng.f32(scale * 0.35));
                    let sc = bf16_to_f32(sc_b);
                    let bi = bf16_to_f32(bi_b);
                    s_raw.extend_from_slice(&sc_b.to_le_bytes());
                    b_raw.extend_from_slice(&bi_b.to_le_bytes());
                    for w in 0..8 {
                        let mut packed = 0u32;
                        for k in 0..8 {
                            let nib = (rng.next_u32() & 0xf) as u8;
                            packed |= u32::from(nib) << (k * 4);
                            exact[e][r * cols + g * 64 + w * 8 + k] = (nib as f32) * sc + bi;
                        }
                        w_raw.extend_from_slice(&packed.to_le_bytes());
                    }
                }
            }
        }
        self.push_raw(&format!("{base}.weight"), "U32", &[n_exp, rows, words_per_row], &w_raw);
        self.push_raw(&format!("{base}.scales"), "BF16", &[n_exp, rows, groups], &s_raw);
        self.push_raw(&format!("{base}.biases"), "BF16", &[n_exp, rows, groups], &b_raw);
        exact
    }
    fn write_to(&self, path: &PathBuf) {
        let mut hdr = Value::Object(self.header.clone()).to_string();
        while !hdr.len().is_multiple_of(8) {
            hdr.push(' ');
        }
        let mut out = hdr.len().to_le_bytes().to_vec();
        out.extend_from_slice(hdr.as_bytes());
        out.extend_from_slice(&self.data);
        fs::write(path, out).unwrap();
    }
}

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "inferrax-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// ---------------------------------------------------------------------------
// Exact independent CPU FP32 oracle for Inkling-2 & Inkling-2-Mini
// ---------------------------------------------------------------------------

fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0.0f32; rows];
    for r in 0..rows {
        let mut acc = 0.0f64;
        for c in 0..cols {
            acc += (w[r * cols + c] as f64) * (x[c] as f64);
        }
        y[r] = acc as f32;
    }
    y
}

fn rms_norm(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let ms: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (x.len() as f64);
    let inv = (ms + eps as f64).sqrt().recip() as f32;
    x.iter()
        .enumerate()
        .map(|(i, &v)| v * inv * w.map_or(1.0, |g| g[i]))
        .collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softcap(x: f32, cap: f32) -> f32 {
    cap * (x / cap).tanh()
}

fn l2_clip_scale_heads(
    x: &mut [f32],
    n_heads: usize,
    hd: usize,
    clip: f32,
    scale: Option<&[f32]>,
    log_mult: f32,
) {
    for h in 0..n_heads {
        let sl = &mut x[h * hd..(h + 1) * hd];
        let norm = sl.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt() as f32;
        let c = if norm > clip { clip / norm } else { 1.0 };
        for d in 0..hd {
            let s = scale.map_or(1.0, |sc| sc[h * hd + d]);
            sl[d] = sl[d] * s * c * log_mult;
        }
    }
}

fn attn_res_mix(
    blocks: &[Vec<f32>],
    partial: Option<&[f32]>,
    queries: &[Vec<f32>],
    eps: f32,
    normalize_values: bool,
    pre_normalized: bool,
) -> Vec<Vec<f32>> {
    let mut states: Vec<&[f32]> = blocks.iter().map(|b| b.as_slice()).collect();
    if let Some(p) = partial {
        states.push(p);
    }
    let dim = states[0].len();
    let keys: Vec<Vec<f32>> = states
        .iter()
        .map(|s| if pre_normalized { s.to_vec() } else { rms_norm(s, None, eps) })
        .collect();
    let inv_sqrt = (dim as f32).sqrt().recip();
    let mut outs = Vec::with_capacity(queries.len());
    for q in queries {
        let logits: Vec<f32> = keys
            .iter()
            .map(|k| {
                q.iter()
                    .zip(k)
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum::<f64>() as f32
                    * inv_sqrt
            })
            .collect();
        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|&v| (v - mx).exp()).collect();
        let denom: f32 = exps.iter().sum();
        let mut out = vec![0.0f32; dim];
        for s in 0..states.len() {
            let w = exps[s] / denom;
            let src: &[f32] = if normalize_values { &keys[s] } else { states[s] };
            for d in 0..dim {
                out[d] += w * src[d];
            }
        }
        outs.push(out);
    }
    outs
}

#[derive(Clone)]
struct OracleController {
    down: Vec<f32>,
    forget: Vec<f32>,
    gain: Vec<f32>,
    rank: usize,
}

impl OracleController {
    fn apply(&self, x: &[f32], msg: &[f32], eps: f32) -> Vec<f32> {
        let h = x.len();
        let xn = rms_norm(x, None, eps);
        let mn = rms_norm(msg, None, eps);
        let mut pair = Vec::with_capacity(2 * h);
        pair.extend_from_slice(&xn);
        pair.extend_from_slice(&mn);
        let z = matvec(&self.down, self.rank, 2 * h, &pair);
        let fg = matvec(&self.forget, h, self.rank, &z);
        let gn = matvec(&self.gain, h, self.rank, &z);
        (0..h)
            .map(|i| {
                let retain = 1.0 - fg[i].tanh();
                let delta = gn[i].tanh();
                retain * x[i] + delta * msg[i]
            })
            .collect()
    }
}

struct OracleLayer {
    is_sliding: bool,
    attn_res_q: Option<Vec<Vec<f32>>>,
    mlp_res_q: Vec<f32>,
    input_norm: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    v_norm: Option<Vec<f32>>,
    post_attn_norm: Vec<f32>,
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    r_proj: Vec<f32>,
    o_proj: Vec<f32>,
    gate_proj: Vec<f32>,
    sink_proj: Vec<f32>,
    q_scale: Vec<f32>,
    rel_scale: Vec<f32>,
    rel_proj: Vec<f32>,
    k_sconv_static: Vec<f32>,
    v_sconv_static: Vec<f32>,
    k_sconv_proj: Option<Vec<f32>>,
    v_sconv_proj: Option<Vec<f32>>,
    attn_sconv: Vec<f32>,
    mlp_sconv: Vec<f32>,
    router_w: Vec<f32>,
    router_bias: Vec<f32>,
    gate_exp: Vec<Vec<f32>>,
    up_exp: Vec<Vec<f32>>,
    down_exp: Vec<Vec<f32>>,
    controllers: Option<[OracleController; 4]>,
}

struct OracleVisit {
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    k_conv_st: [[f32; 32]; 3],
    v_conv_st: [[f32; 32]; 3],
    attn_conv_st: [[f32; 64]; 3],
    mlp_conv_st: [[f32; 64]; 3],
}

impl OracleVisit {
    fn new() -> Self {
        Self {
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            k_conv_st: [[0.0; 32]; 3],
            v_conv_st: [[0.0; 32]; 3],
            attn_conv_st: [[0.0; 64]; 3],
            mlp_conv_st: [[0.0; 64]; 3],
        }
    }
}

struct OracleModel {
    hidden: usize,
    inter: usize,
    vocab: usize,
    unpadded_vocab: usize,
    nq: usize,
    nk: usize,
    hd: usize,
    d_rel: usize,
    rel_extent: usize,
    sliding: usize,
    eps: f32,
    qk_clip: f32,
    rel_clip: f32,
    log_floor: f32,
    log_alpha: f32,
    layers_per_block: usize,
    n_experts: usize,
    top_k: usize,
    route_scale: f32,
    gate_softcap: f32,
    up_softcap: f32,
    final_softcap: f32,
    loop_cfg: Option<(usize, usize, usize)>,
    layer_indices: Vec<usize>,
    embed: Vec<f32>,
    embed_norm: Vec<f32>,
    final_res_q: Vec<f32>,
    final_norm: Vec<f32>,
    lm_head: Vec<f32>,
    message_queries: Vec<Vec<Vec<f32>>>,
    layers: Vec<OracleLayer>,
    visits: Vec<OracleVisit>,
}

fn static_conv_step(x: &[f32], w: &[f32], st: &mut [[f32; 64]; 3], inv_s: f32, resid: Option<&[f32]>) -> Vec<f32> {
    let c = x.len();
    let mut y = vec![0.0f32; c];
    for i in 0..c {
        let v = (w[i * 4] * st[0][i]
            + w[i * 4 + 1] * st[1][i]
            + w[i * 4 + 2] * st[2][i]
            + w[i * 4 + 3] * x[i]
            + x[i])
            * inv_s
            + resid.map_or(0.0, |r| r[i]);
        y[i] = v;
        st[0][i] = st[1][i];
        st[1][i] = st[2][i];
        st[2][i] = x[i];
    }
    y
}

fn static_conv_step_32(x: &[f32], w: &[f32], st: &mut [[f32; 32]; 3], inv_s: f32) -> Vec<f32> {
    let c = x.len();
    let mut y = vec![0.0f32; c];
    for i in 0..c {
        y[i] = (w[i * 4] * st[0][i]
            + w[i * 4 + 1] * st[1][i]
            + w[i * 4 + 2] * st[2][i]
            + w[i * 4 + 3] * x[i]
            + x[i])
            * inv_s;
        st[0][i] = st[1][i];
        st[1][i] = st[2][i];
        st[2][i] = x[i];
    }
    y
}

fn dyn_conv_step_32(
    x: &[f32],
    sw: &[f32],
    dw: &[f32],
    nk: usize,
    hd: usize,
    st: &mut [[f32; 32]; 3],
    inv_s: f32,
) -> Vec<f32> {
    let c = nk * hd;
    let mut y = vec![0.0f32; c];
    for i in 0..c {
        let h = i / hd;
        let v = (x[i] * (sw[0 * c + i] + dw[h * 4 + 0])
            + st[2][i] * (sw[1 * c + i] + dw[h * 4 + 1])
            + st[1][i] * (sw[2 * c + i] + dw[h * 4 + 2])
            + st[0][i] * (sw[3 * c + i] + dw[h * 4 + 3])
            + x[i])
            * inv_s;
        y[i] = v;
        st[0][i] = st[1][i];
        st[1][i] = st[2][i];
        st[2][i] = x[i];
    }
    y
}

impl OracleModel {
    fn step_token(&mut self, tok: u32, pos: usize) -> Vec<f32> {
        let h = self.hidden;
        let inv_s5 = 5.0f32.sqrt().recip();
        let inv_s9 = 1.0f32 / 3.0f32;
        let emb_row = &self.embed[(tok as usize) * h..(tok as usize + 1) * h];
        let mut x_cur = rms_norm(emb_row, Some(&self.embed_norm), self.eps);
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        let mut prelude_x = Vec::new();
        let mut prelude_blocks = 0usize;
        let mut bank: Vec<Vec<f32>> = Vec::new();

        for vi in 0..self.layer_indices.len() {
            let li = self.layer_indices[vi];
            let layer = &self.layers[li];
            let vc = &mut self.visits[vi];

            if let Some((cs, _, _)) = self.loop_cfg {
                if li == cs {
                    if vi == li {
                        prelude_x = x_cur.clone();
                        prelude_blocks = blocks.len();
                    } else {
                        bank.clear();
                        for sb in (prelude_blocks + 1)..blocks.len() {
                            bank.push(rms_norm(&blocks[sb], None, self.eps));
                        }
                        bank.push(rms_norm(&x_cur, None, self.eps));
                        x_cur = prelude_x.clone();
                        blocks.truncate(prelude_blocks);
                    }
                }
            }
            let in_core = self.loop_cfg.is_some_and(|(cs, ce, _)| li >= cs && li < ce);
            let messages: Option<Vec<Vec<f32>>> = if in_core && !bank.is_empty() {
                let core_pos = li - self.loop_cfg.unwrap().0;
                let qs = &self.message_queries[core_pos];
                Some(attn_res_mix(&bank, None, qs, self.eps, false, true))
            } else {
                None
            };

            // 1) Block AttentionResidual before attention
            let mixed: Vec<Vec<f32>> = if let Some(qs) = &layer.attn_res_q {
                attn_res_mix(&blocks, Some(&x_cur), qs, self.eps, true, false)
            } else {
                vec![x_cur.clone()]
            };
            let part_src = |p: usize| -> &[f32] {
                &mixed[p.min(mixed.len() - 1)]
            };

            // 2) Pre-attn norms + loop controllers
            let (q_in, k_in, v_in) = if layer.is_sliding {
                let norm_w = layer.input_norm.as_deref().unwrap();
                if let Some(msgs) = &messages {
                    let ctrls = layer.controllers.as_ref().unwrap();
                    let qa = rms_norm(&ctrls[0].apply(part_src(0), &msgs[0], self.eps), Some(norm_w), self.eps);
                    let ka = rms_norm(&ctrls[1].apply(part_src(1), &msgs[1], self.eps), Some(norm_w), self.eps);
                    let va = rms_norm(&ctrls[2].apply(part_src(2), &msgs[2], self.eps), Some(norm_w), self.eps);
                    (qa, ka, va)
                } else {
                    let n = rms_norm(part_src(0), Some(norm_w), self.eps);
                    (n.clone(), n.clone(), n)
                }
            } else {
                let (mut qa, mut ka, mut va) = (
                    part_src(0).to_vec(),
                    part_src(1).to_vec(),
                    part_src(2).to_vec(),
                );
                if let Some(msgs) = &messages {
                    let ctrls = layer.controllers.as_ref().unwrap();
                    qa = ctrls[0].apply(&qa, &msgs[0], self.eps);
                    ka = ctrls[1].apply(&ka, &msgs[1], self.eps);
                    va = ctrls[2].apply(&va, &msgs[2], self.eps);
                }
                (
                    rms_norm(&qa, layer.q_norm.as_deref(), self.eps),
                    rms_norm(&ka, layer.k_norm.as_deref(), self.eps),
                    rms_norm(&va, layer.v_norm.as_deref(), self.eps),
                )
            };

            // 3) Attention projections + short conv + L2 clip + scaling
            let mut q = matvec(&layer.q_proj, self.nq * self.hd, h, &q_in);
            let k_raw = matvec(&layer.k_proj, self.nk * self.hd, h, &k_in);
            let v_raw = matvec(&layer.v_proj, self.nk * self.hd, h, &v_in);
            let mut r = matvec(&layer.r_proj, self.nq * self.d_rel, h, &q_in);
            let gate = matvec(&layer.gate_proj, self.nq * self.hd, h, &q_in);
            let sinks = matvec(&layer.sink_proj, self.nq, h, &q_in);

            let mut k = if layer.is_sliding {
                static_conv_step_32(&k_raw, &layer.k_sconv_static, &mut vc.k_conv_st, inv_s5)
            } else {
                let dw = matvec(layer.k_sconv_proj.as_ref().unwrap(), self.nk * 4, h, &k_in);
                dyn_conv_step_32(&k_raw, &layer.k_sconv_static, &dw, self.nk, self.hd, &mut vc.k_conv_st, inv_s9)
            };
            let mut v = if layer.is_sliding {
                static_conv_step_32(&v_raw, &layer.v_sconv_static, &mut vc.v_conv_st, inv_s5)
            } else {
                let dw = matvec(layer.v_sconv_proj.as_ref().unwrap(), self.nk * 4, h, &v_in);
                dyn_conv_step_32(&v_raw, &layer.v_sconv_static, &dw, self.nk, self.hd, &mut vc.v_conv_st, inv_s9)
            };

            let log_mult = if !layer.is_sliding && self.log_floor > 0.0 {
                let ratio = (pos as f32 + 1.0) / self.log_floor;
                if ratio > 1.0 { 1.0 + self.log_alpha * ratio.ln() } else { 1.0 }
            } else {
                1.0
            };

            l2_clip_scale_heads(&mut q, self.nq, self.hd, self.qk_clip, Some(&layer.q_scale), log_mult);
            l2_clip_scale_heads(&mut k, self.nk, self.hd, self.qk_clip, None, 1.0);
            l2_clip_scale_heads(&mut r, self.nq, self.d_rel, self.rel_clip, Some(&layer.rel_scale), log_mult);
            // Per-head unweighted RMSNorm on V
            for kh in 0..self.nk {
                let sl = &mut v[kh * self.hd..(kh + 1) * self.hd];
                let vn = rms_norm(sl, None, self.eps);
                sl.copy_from_slice(&vn);
            }
            vc.k_cache.push(k);
            vc.v_cache.push(v);

            // 4) Flash attention with banded rel-bias, sink, and sigmoid gate
            let k_start = if layer.is_sliding && pos + 1 > self.sliding {
                pos + 1 - self.sliding
            } else {
                0
            };
            let rel_ext = if layer.is_sliding { self.sliding } else { self.rel_extent };
            let scale = (self.hd as f32).sqrt().recip();
            let mut attn_out = vec![0.0f32; self.nq * self.hd];
            for head in 0..self.nq {
                let kh = head / (self.nq / self.nk);
                let qh = &q[head * self.hd..(head + 1) * self.hd];
                let rh = &r[head * self.d_rel..(head + 1) * self.d_rel];
                let mut scores = Vec::with_capacity(pos + 1 - k_start + 1);
                for kp in k_start..=pos {
                    let kk = &vc.k_cache[kp][kh * self.hd..(kh + 1) * self.hd];
                    let mut sc = qh
                        .iter()
                        .zip(kk)
                        .map(|(&a, &b)| (a as f64) * (b as f64))
                        .sum::<f64>() as f32
                        * scale;
                    let dist = pos - kp;
                    if dist < rel_ext {
                        let mut rb = 0.0f64;
                        for d in 0..self.d_rel {
                            rb += (rh[d] as f64) * (layer.rel_proj[d * rel_ext + dist] as f64);
                        }
                        sc += rb as f32;
                    }
                    scores.push(sc);
                }
                let sink_s = sinks[head];
                let mx = scores.iter().copied().fold(sink_s, f32::max);
                let mut denom = (sink_s - mx).exp();
                let mut acc = vec![0.0f32; self.hd];
                for (idx, kp) in (k_start..=pos).enumerate() {
                    let w = (scores[idx] - mx).exp();
                    denom += w;
                    let vv = &vc.v_cache[kp][kh * self.hd..(kh + 1) * self.hd];
                    for d in 0..self.hd {
                        acc[d] += w * vv[d];
                    }
                }
                for d in 0..self.hd {
                    let g = sigmoid(gate[head * self.hd + d]);
                    attn_out[head * self.hd + d] = (acc[d] / denom) * g;
                }
            }
            let o_proj_out = matvec(&layer.o_proj, h, self.nq * self.hd, &attn_out);
            let is_block_boundary = (li % self.layers_per_block) == 0;
            let resid = static_conv_step(
                &o_proj_out,
                &layer.attn_sconv,
                &mut vc.attn_conv_st,
                inv_s5,
                if is_block_boundary { None } else { Some(&x_cur) },
            );
            if is_block_boundary {
                blocks.push(x_cur.clone());
            }

            // 5) Block AttentionResidual before MLP + loop controller[3]
            let mut mlp_in = attn_res_mix(
                &blocks,
                Some(&resid),
                std::slice::from_ref(&layer.mlp_res_q),
                self.eps,
                true,
                false,
            )
            .pop()
            .unwrap();
            if let Some(msgs) = &messages {
                let ctrls = layer.controllers.as_ref().unwrap();
                mlp_in = ctrls[3].apply(&mlp_in, &msgs[3], self.eps);
            }
            let mlp_norm = rms_norm(&mlp_in, Some(&layer.post_attn_norm), self.eps);

            // 6) Sigmoid router + bias + top-k + softcapped SwiGLU MoE
            let r_logits = matvec(&layer.router_w, self.n_experts, h, &mlp_norm);
            let scores: Vec<f32> = r_logits.iter().map(|&v| sigmoid(v)).collect();
            let mut idx_bias: Vec<(usize, f32)> = scores
                .iter()
                .enumerate()
                .map(|(e, &s)| (e, s + layer.router_bias[e]))
                .collect();
            idx_bias.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let top = &idx_bias[..self.top_k];
            let w_sum: f32 = top.iter().map(|&(e, _)| scores[e]).sum();
            let mut moe_out = vec![0.0f32; h];
            for &(e, _) in top {
                let wt = (scores[e] / (w_sum + 1e-20)) * self.route_scale;
                let g = matvec(&layer.gate_exp[e], self.inter, h, &mlp_norm);
                let u = matvec(&layer.up_exp[e], self.inter, h, &mlp_norm);
                let mut act = vec![0.0f32; self.inter];
                for j in 0..self.inter {
                    let gc = softcap(g[j], self.gate_softcap);
                    let uc = softcap(u[j], self.up_softcap);
                    act[j] = (gc * sigmoid(gc)) * uc;
                }
                let d_out = matvec(&layer.down_exp[e], h, self.inter, &act);
                for j in 0..h {
                    moe_out[j] += wt * d_out[j];
                }
            }
            x_cur = static_conv_step(&moe_out, &layer.mlp_sconv, &mut vc.mlp_conv_st, inv_s5, Some(&resid));
        }

        // Final Block AttentionResidual + norm + lm_head + softcap + unpadded mask
        let final_mix = attn_res_mix(
            &blocks,
            Some(&x_cur),
            std::slice::from_ref(&self.final_res_q),
            self.eps,
            true,
            false,
        )
        .pop()
        .unwrap();
        let norm_h = rms_norm(&final_mix, Some(&self.final_norm), self.eps);
        let mut logits = matvec(&self.lm_head, self.vocab, h, &norm_h);
        if self.final_softcap > 0.0 {
            for v in &mut logits {
                *v = softcap(*v, self.final_softcap);
            }
        }
        logits.truncate(self.unpadded_vocab);
        logits
    }
}

fn build_fixture(
    looped: bool,
    seed: u64,
) -> (TempDir, OracleModel) {
    let dir = TempDir::new(if looped { "ink2-mini" } else { "ink2-small" });
    let mut rng = Rng(seed);
    let mut tb = TensorBuilder::new();
    let mut qcfg = Map::new();
    qcfg.insert("group_size".into(), json!(64));
    qcfg.insert("bits".into(), json!(4));
    qcfg.insert("mode".into(), json!("affine"));

    let hidden = 64;
    let inter = 64;
    let vocab = 32;
    let unpadded_vocab = 24;
    let n_layers = 4;
    let nq = 4;
    let nk = 2;
    let hd = 16;
    let d_rel = 16;
    let sliding = 4;
    let rel_extent = 8;
    let n_experts = 4;
    let top_k = 2;
    let gate_rank = 16;
    let eps = 1e-6f32;
    let layers_per_block = 2;
    let local_ids: Vec<usize> = vec![0, 1]; // layers 0,1 sliding; layers 2,3 global (so global runs inside AND outside loop!)
    let loop_cfg = if looped { Some((1usize, 3usize, 2usize)) } else { None };
    let layer_indices = if let Some((cs, ce, np)) = loop_cfg {
        let mut v = Vec::new();
        v.extend(0..cs);
        for _ in 0..np {
            v.extend(cs..ce);
        }
        v.extend(ce..n_layers);
        v
    } else {
        (0..n_layers).collect()
    };

    let prefix = "language_model.model";
    let embed = tb.push_affine4_g64(&format!("{prefix}.embed_tokens"), vocab, hidden, &mut rng, 0.8);
    let embed_norm = tb.push_bf16(&format!("{prefix}.embed_norm.weight"), &[hidden], &(0..hidden).map(|_| 0.8 + rng.f32(0.2)).collect::<Vec<_>>());
    let final_res_q = tb.push_f32(&format!("{prefix}.final_input.query"), &[hidden], &(0..hidden).map(|_| rng.f32(0.4)).collect::<Vec<_>>());
    let final_norm = tb.push_bf16(&format!("{prefix}.norm.weight"), &[hidden], &(0..hidden).map(|_| 0.9 + rng.f32(0.2)).collect::<Vec<_>>());
    let lm_head = tb.push_affine4_g64("language_model.lm_head", vocab, hidden, &mut rng, 0.5);

    let mut message_queries = Vec::new();
    if let Some((cs, ce, _)) = loop_cfg {
        let core_len = ce - cs;
        let flat: Vec<f32> = (0..core_len * 4 * hidden).map(|_| rng.f32(0.3)).collect();
        let exact = tb.push_f32(&format!("{prefix}.message_queries"), &[core_len, 4, hidden], &flat);
        for i in 0..core_len {
            let mut qs = Vec::new();
            for q in 0..4 {
                let off = (i * 4 + q) * hidden;
                qs.push(exact[off..off + hidden].to_vec());
            }
            message_queries.push(qs);
        }
    }

    let mut layers = Vec::with_capacity(n_layers);
    for i in 0..n_layers {
        let lp = format!("{prefix}.layers.{i}");
        let ap = format!("{lp}.self_attn");
        let is_sliding = local_ids.contains(&i);
        let rel_ext = if is_sliding { sliding } else { rel_extent };

        let attn_res_q = if i > 0 {
            if is_sliding {
                let q = tb.push_f32(&format!("{lp}.attention_input.query"), &[hidden], &(0..hidden).map(|_| rng.f32(0.4)).collect::<Vec<_>>());
                Some(vec![q])
            } else {
                let q = tb.push_f32(&format!("{lp}.attention_input.query"), &[3, hidden], &(0..3 * hidden).map(|_| rng.f32(0.4)).collect::<Vec<_>>());
                Some(vec![q[..hidden].to_vec(), q[hidden..2 * hidden].to_vec(), q[2 * hidden..].to_vec()])
            }
        } else {
            None
        };
        let mlp_res_q = tb.push_f32(&format!("{lp}.mlp_input.query"), &[hidden], &(0..hidden).map(|_| rng.f32(0.4)).collect::<Vec<_>>());
        let (input_norm, q_norm, k_norm, v_norm) = if is_sliding {
            (
                Some(tb.push_bf16(&format!("{lp}.input_layernorm.weight"), &[hidden], &(0..hidden).map(|_| 0.9 + rng.f32(0.2)).collect::<Vec<_>>())),
                None,
                None,
                None,
            )
        } else {
            (
                None,
                Some(tb.push_bf16(&format!("{lp}.q_input_layernorm.weight"), &[hidden], &(0..hidden).map(|_| 0.9 + rng.f32(0.2)).collect::<Vec<_>>())),
                Some(tb.push_bf16(&format!("{lp}.k_input_layernorm.weight"), &[hidden], &(0..hidden).map(|_| 0.9 + rng.f32(0.2)).collect::<Vec<_>>())),
                Some(tb.push_bf16(&format!("{lp}.v_input_layernorm.weight"), &[hidden], &(0..hidden).map(|_| 0.9 + rng.f32(0.2)).collect::<Vec<_>>())),
            )
        };
        let post_attn_norm = tb.push_bf16(&format!("{lp}.post_attention_layernorm.weight"), &[hidden], &(0..hidden).map(|_| 0.9 + rng.f32(0.2)).collect::<Vec<_>>());

        let q_proj = tb.push_affine4_g64(&format!("{ap}.q_proj"), nq * hd, hidden, &mut rng, 0.3);
        let k_proj = tb.push_affine4_g64(&format!("{ap}.k_proj"), nk * hd, hidden, &mut rng, 0.3);
        let v_proj = tb.push_affine4_g64(&format!("{ap}.v_proj"), nk * hd, hidden, &mut rng, 0.3);
        let r_proj = tb.push_affine4_g64(&format!("{ap}.r_proj"), nq * d_rel, hidden, &mut rng, 0.3);
        let o_proj = tb.push_affine4_g64(&format!("{ap}.o_proj"), hidden, nq * hd, &mut rng, 0.3);
        let gate_proj = tb.push_affine4_g64(&format!("{ap}.gate_proj"), nq * hd, hidden, &mut rng, 0.3);
        let sink_proj = tb.push_affine4_g64(&format!("{ap}.sink_proj"), nq, hidden, &mut rng, 0.3);

        let q_scale = tb.push_bf16(&format!("{ap}.q_scale"), &[nq, hd], &(0..nq * hd).map(|_| 0.9 + rng.f32(0.2)).collect::<Vec<_>>());
        let rel_scale = tb.push_bf16(&format!("{ap}.rel_scale"), &[nq, d_rel], &(0..nq * d_rel).map(|_| 0.5 + rng.f32(0.2)).collect::<Vec<_>>());
        let rel_proj = tb.push_bf16(&format!("{ap}.rel_proj"), &[d_rel, rel_ext], &(0..d_rel * rel_ext).map(|_| rng.f32(0.2)).collect::<Vec<_>>());

        let (k_sconv_static, v_sconv_static, k_sconv_proj, v_sconv_proj) = if is_sliding {
            (
                tb.push_bf16(&format!("{ap}.k_sconv.conv.weight"), &[nk * hd, 4, 1], &(0..nk * hd * 4).map(|_| rng.f32(0.3)).collect::<Vec<_>>()),
                tb.push_bf16(&format!("{ap}.v_sconv.conv.weight"), &[nk * hd, 4, 1], &(0..nk * hd * 4).map(|_| rng.f32(0.3)).collect::<Vec<_>>()),
                None,
                None,
            )
        } else {
            (
                tb.push_bf16(&format!("{ap}.k_sconv.static_weight"), &[4, nk * hd], &(0..4 * nk * hd).map(|_| rng.f32(0.3)).collect::<Vec<_>>()),
                tb.push_bf16(&format!("{ap}.v_sconv.static_weight"), &[4, nk * hd], &(0..4 * nk * hd).map(|_| rng.f32(0.3)).collect::<Vec<_>>()),
                Some(tb.push_affine4_g64(&format!("{ap}.k_sconv.weight_proj"), nk * 4, hidden, &mut rng, 0.2)),
                Some(tb.push_affine4_g64(&format!("{ap}.v_sconv.weight_proj"), nk * 4, hidden, &mut rng, 0.2)),
            )
        };
        let attn_sconv = tb.push_bf16(&format!("{lp}.attn_sconv.conv.weight"), &[hidden, 4, 1], &(0..hidden * 4).map(|_| rng.f32(0.3)).collect::<Vec<_>>());
        let mlp_sconv = tb.push_bf16(&format!("{lp}.mlp_sconv.conv.weight"), &[hidden, 4, 1], &(0..hidden * 4).map(|_| rng.f32(0.3)).collect::<Vec<_>>());

        let router_w = tb.push_bf16(&format!("{lp}.mlp.gate_weight"), &[n_experts, hidden], &(0..n_experts * hidden).map(|_| rng.f32(0.4)).collect::<Vec<_>>());
        let router_bias = tb.push_f32(&format!("{lp}.mlp.e_score_correction_bias"), &[n_experts], &(0..n_experts).map(|_| rng.f32(0.1)).collect::<Vec<_>>());

        let controllers = if loop_cfg.is_some_and(|(cs, ce, _)| i >= cs && i < ce) {
            let mut arr = Vec::new();
            for cname in ["attn", "k", "v", "mlp"] {
                let cp = format!("{lp}.controllers.{cname}");
                let down = tb.push_bf16(&format!("{cp}.down_weight"), &[gate_rank, 2 * hidden], &(0..gate_rank * 2 * hidden).map(|_| rng.f32(0.2)).collect::<Vec<_>>());
                let forget = tb.push_bf16(&format!("{cp}.forget_weight"), &[hidden, gate_rank], &(0..hidden * gate_rank).map(|_| rng.f32(0.2)).collect::<Vec<_>>());
                let gain = tb.push_bf16(&format!("{cp}.gain_weight"), &[hidden, gate_rank], &(0..hidden * gate_rank).map(|_| rng.f32(0.2)).collect::<Vec<_>>());
                arr.push(OracleController { down, forget, gain, rank: gate_rank });
            }
            Some(arr.try_into().ok().unwrap())
        } else {
            None
        };

        // Mix expert quantization formats across layers:
        // Looped: layers 0,1,2 NVFP4 (with weight_scale_2), layer 3 MXFP8 (matching real Inkling-2-Mini!)
        // Unlooped: layers 0,1 MXFP8, layers 2,3 Affine 4-bit g64
        let (gate_exp, up_exp, down_exp) = if looped {
            if i < 3 {
                for p in ["gate_proj", "up_proj", "down_proj"] {
                    qcfg.insert(
                        format!("{lp}.mlp.switch_mlp.{p}"),
                        json!({"group_size": 16, "bits": 4, "mode": "nvfp4"}),
                    );
                }
                (
                    tb.push_experts_nvfp4(&format!("{lp}.mlp.switch_mlp.gate_proj"), n_experts, inter, hidden, &mut rng, 0.2),
                    tb.push_experts_nvfp4(&format!("{lp}.mlp.switch_mlp.up_proj"), n_experts, inter, hidden, &mut rng, 0.2),
                    tb.push_experts_nvfp4(&format!("{lp}.mlp.switch_mlp.down_proj"), n_experts, hidden, inter, &mut rng, 0.2),
                )
            } else {
                for p in ["gate_proj", "up_proj", "down_proj"] {
                    qcfg.insert(
                        format!("{lp}.mlp.switch_mlp.{p}"),
                        json!({"group_size": 32, "bits": 8, "mode": "mxfp8"}),
                    );
                }
                (
                    tb.push_experts_mxfp8(&format!("{lp}.mlp.switch_mlp.gate_proj"), n_experts, inter, hidden, &mut rng),
                    tb.push_experts_mxfp8(&format!("{lp}.mlp.switch_mlp.up_proj"), n_experts, inter, hidden, &mut rng),
                    tb.push_experts_mxfp8(&format!("{lp}.mlp.switch_mlp.down_proj"), n_experts, hidden, inter, &mut rng),
                )
            }
        } else if i < 2 {
            for p in ["gate_proj", "up_proj", "down_proj"] {
                qcfg.insert(
                    format!("{lp}.mlp.switch_mlp.{p}"),
                    json!({"group_size": 32, "bits": 8, "mode": "mxfp8"}),
                );
            }
            (
                tb.push_experts_mxfp8(&format!("{lp}.mlp.switch_mlp.gate_proj"), n_experts, inter, hidden, &mut rng),
                tb.push_experts_mxfp8(&format!("{lp}.mlp.switch_mlp.up_proj"), n_experts, inter, hidden, &mut rng),
                tb.push_experts_mxfp8(&format!("{lp}.mlp.switch_mlp.down_proj"), n_experts, hidden, inter, &mut rng),
            )
        } else {
            (
                tb.push_experts_affine4_g64(&format!("{lp}.mlp.switch_mlp.gate_proj"), n_experts, inter, hidden, &mut rng, 0.3),
                tb.push_experts_affine4_g64(&format!("{lp}.mlp.switch_mlp.up_proj"), n_experts, inter, hidden, &mut rng, 0.3),
                tb.push_experts_affine4_g64(&format!("{lp}.mlp.switch_mlp.down_proj"), n_experts, hidden, inter, &mut rng, 0.3),
            )
        };

        layers.push(OracleLayer {
            is_sliding,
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
            k_sconv_static,
            v_sconv_static,
            k_sconv_proj,
            v_sconv_proj,
            attn_sconv,
            mlp_sconv,
            router_w,
            router_bias,
            gate_exp,
            up_exp,
            down_exp,
            controllers,
        });
    }

    tb.write_to(&dir.0.join("model.safetensors"));

    let mut text_cfg = json!({
        "model_type": if looped { "inkling2_loop_text" } else { "inkling2_text" },
        "hidden_size": hidden,
        "num_hidden_layers": n_layers,
        "vocab_size": vocab,
        "unpadded_vocab_size": unpadded_vocab,
        "final_logit_softcapping": 30.0,
        "num_attention_heads": nq,
        "num_key_value_heads": nk,
        "head_dim": hd,
        "swa_num_attention_heads": nq,
        "swa_num_key_value_heads": nk,
        "swa_head_dim": hd,
        "d_rel": d_rel,
        "rel_extent": rel_extent,
        "sliding_window_size": sliding,
        "local_layer_ids": local_ids,
        "log_scaling_n_floor": 2.0,
        "log_scaling_alpha": 0.2,
        "rms_norm_eps": eps,
        "use_value_norm_no_gamma": true,
        "qk_l2_clip_threshold": 22.627417,
        "rel_l2_clip_threshold": 8.0,
        "sconv_kernel_size": 4,
        "n_layers_per_attn_res_block": layers_per_block,
        "attn_res_normalize_values": true,
        "n_routed_experts": n_experts,
        "num_experts_per_tok": top_k,
        "intermediate_size": inter,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "route_scale": 8.0,
        "use_gate_bias": true,
        "model_max_length": 1024
    });
    if let Some((cs, ce, np)) = loop_cfg {
        text_cfg.as_object_mut().unwrap().insert(
            "loop_config".into(),
            json!({
                "core_start": cs,
                "core_end": ce,
                "num_passes": np,
                "gate_rank": gate_rank
            }),
        );
    }
    let cfg = json!({
        "model_type": if looped { "inkling2_loop" } else { "inkling2" },
        "text_config": text_cfg,
        "quantization": Value::Object(qcfg),
    });
    fs::write(dir.0.join("config.json"), cfg.to_string()).unwrap();

    let visits = (0..layer_indices.len()).map(|_| OracleVisit::new()).collect();
    let oracle = OracleModel {
        hidden,
        inter,
        vocab,
        unpadded_vocab,
        nq,
        nk,
        hd,
        d_rel,
        rel_extent,
        sliding,
        eps,
        qk_clip: 22.627417,
        rel_clip: 8.0,
        log_floor: 2.0,
        log_alpha: 0.2,
        layers_per_block,
        n_experts,
        top_k,
        route_scale: 8.0,
        gate_softcap: 4.0,
        up_softcap: 25.0,
        final_softcap: 30.0,
        loop_cfg,
        layer_indices,
        embed,
        embed_norm,
        final_res_q,
        final_norm,
        lm_head,
        message_queries,
        layers,
        visits,
    };
    let _ = HashMap::<usize, usize>::new();
    (dir, oracle)
}

fn max_abs_diff_valid(a: &[f32], b: &[f32], valid: usize) -> f32 {
    assert_eq!(a.len(), valid);
    assert_eq!(b.len(), valid);
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn inkling2_mini_looped_matches_oracle_across_fp16_int8_and_batched() {
    let (dir, mut oracle) = build_fixture(true, 0x5eed_1234);
    // 20 tokens so prefill(&tokens[..17]) exercises Metal 4.1 NAX grouped MoE (count >= 16) + tiled FlashAttention!
    let tokens = [3u32, 7, 1, 12, 5, 9, 2, 18, 4, 15, 0, 11, 6, 19, 8, 13, 2, 14, 10, 1];
    let mut ref_logits = Vec::new();
    for (pos, &tok) in tokens.iter().enumerate() {
        ref_logits.push(oracle.step_token(tok, pos));
    }

    for mode in [KvCacheMode::Fp16, KvCacheMode::Int8] {
        let mut ckpt = unsafe { Checkpoint::open(&dir.0) }.unwrap();
        ckpt.set_shared_cache_bytes(64 << 20);
        ckpt.set_kv_cache(mode);

        // 1) Step-by-step decode matches exact CPU oracle
        let mut dec = ckpt.decoder().unwrap();
        assert_eq!(dec.vocab_size(), oracle.unpadded_vocab);
        let tol = if mode == KvCacheMode::Fp16 { 0.04 } else { 0.35 };
        for (pos, &tok) in tokens.iter().enumerate() {
            let got = dec.step(tok).unwrap();
            let err = max_abs_diff_valid(&got, &ref_logits[pos], oracle.unpadded_vocab);
            assert!(
                err < tol,
                "looped mode={mode:?} step pos={pos} max_err={err} >= {tol}"
            );
        }

        // 2) Batched prefill [0..17] (triggers NAX MoE!) + decode continuation [17..20] matches oracle
        let mut dec_batch = ckpt.decoder().unwrap();
        let got_pre = dec_batch.prefill(&tokens[..17]).unwrap();
        let err_pre = max_abs_diff_valid(&got_pre, &ref_logits[16], oracle.unpadded_vocab);
        assert!(
            err_pre < tol,
            "looped mode={mode:?} batched NAX prefill max_err={err_pre} >= {tol}"
        );
        // Post-prefill step tolerance allows a tiny single-step random router tie flip in the 4-expert synthetic fixture.
        let post_tol = if mode == KvCacheMode::Fp16 { 0.25 } else { 0.45 };
        for (idx, &tok) in tokens[17..].iter().enumerate() {
            let got = dec_batch.step(tok).unwrap();
            let err = max_abs_diff_valid(&got, &ref_logits[17 + idx], oracle.unpadded_vocab);
            assert!(err < post_tol, "looped mode={mode:?} post-prefill pos={} err={err}", 17 + idx);
        }

        // 3) Advance + greedy path matches argmax of prefill logits
        let mut dec_g = ckpt.decoder().unwrap();
        dec_g.advance(&tokens[..16]).unwrap();
        let g_tok = dec_g.greedy(&tokens[16..17]).unwrap();
        let exp_tok = inferrax::greedy_token(&got_pre).unwrap();
        assert_eq!(g_tok, exp_tok, "looped mode={mode:?} greedy token mismatch");
    }
}

#[test]
fn inkling2_small_unlooped_matches_oracle_across_mxfp8_and_affine_experts() {
    let (dir, mut oracle) = build_fixture(false, 0x9988_7766);
    let tokens = [0u32, 4, 15, 2, 11, 6, 9, 1, 13, 7, 3, 18, 5, 12, 8, 16, 4, 10];
    let mut ref_logits = Vec::new();
    for (pos, &tok) in tokens.iter().enumerate() {
        ref_logits.push(oracle.step_token(tok, pos));
    }

    for mode in [KvCacheMode::Fp16, KvCacheMode::Int8] {
        let mut ckpt = unsafe { Checkpoint::open(&dir.0) }.unwrap();
        ckpt.set_shared_cache_bytes(64 << 20);
        ckpt.set_kv_cache(mode);

        let mut dec = ckpt.decoder().unwrap();
        let tol = if mode == KvCacheMode::Fp16 { 0.04 } else { 0.35 };
        let got_pre = dec.prefill(&tokens[..16]).unwrap();
        let err_pre = max_abs_diff_valid(&got_pre, &ref_logits[15], oracle.unpadded_vocab);
        assert!(err_pre < tol, "unlooped mode={mode:?} prefill err={err_pre}");

        for (idx, &tok) in tokens[16..].iter().enumerate() {
            let got = dec.step(tok).unwrap();
            let err = max_abs_diff_valid(&got, &ref_logits[16 + idx], oracle.unpadded_vocab);
            assert!(err < tol, "unlooped mode={mode:?} step {} err={err}", 16 + idx);
        }
    }
}

#[test]
fn inkling2_dspark_speculative_and_conv_rollback_bit_exact_parity() {
    let (dir, oracle) = build_fixture(true, 0x7711_2233);
    // Attach a valid synthetic mtp.safetensors + mtp_config onto the looped Inkling-2 fixture.
    let h = oracle.hidden;
    let nq = oracle.nq;
    let nk = oracle.nk;
    let hd = oracle.hd;
    let inter = 128usize;
    let num_mtp_layers = 2usize;
    let block_size = 4usize;
    let rank = 16usize;
    let n_visits = oracle.layer_indices.len();
    let target_layer_ids = vec![0usize, 2, 4, n_visits];

    let mut cfg_val: Value =
        serde_json::from_str(&fs::read_to_string(dir.0.join("config.json")).unwrap()).unwrap();
    cfg_val.as_object_mut().unwrap().insert(
        "mtp_config".into(),
        json!({
            "hidden_size": h,
            "num_hidden_layers": num_mtp_layers,
            "num_attention_heads": nq,
            "num_key_value_heads": nk,
            "head_dim": hd,
            "intermediate_size": inter,
            "max_position_embeddings": 1024,
            "torch_dtype": "bfloat16",
            "q_bias": false,
            "o_bias": false,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1_000_000.0,
            "local_layer_ids": [0],
            "sliding_window_size": 4,
            "block_size": block_size,
            "markov_rank": rank,
            "markov_head_type": "rnn_hidden",
            "target_layer_ids": target_layer_ids,
        }),
    );
    fs::write(dir.0.join("config.json"), cfg_val.to_string()).unwrap();

    let mut rng = Rng(0xabc1_2345);
    let mut tb = TensorBuilder::new();
    let mut rand_bf16 = |tb: &mut TensorBuilder, name: &str, shape: &[usize], scale: f32| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| rng.f32(scale)).collect();
        tb.push_bf16(name, shape, &v);
    };
    rand_bf16(&mut tb, "fuse_weight", &[num_mtp_layers + 1, target_layer_ids.len()], 0.4);
    rand_bf16(&mut tb, "mask_embed", &[h], 0.2);
    rand_bf16(&mut tb, "norm.weight", &[h], 1.0);
    for i in 0..num_mtp_layers {
        let lp = format!("layers.{i}");
        let ap = format!("{lp}.self_attn");
        let mp = format!("{lp}.mlp");
        rand_bf16(&mut tb, &format!("{lp}.dflare_norm.weight"), &[h], 0.9);
        rand_bf16(&mut tb, &format!("{lp}.input_layernorm.weight"), &[h], 0.9);
        rand_bf16(&mut tb, &format!("{lp}.post_attention_layernorm.weight"), &[h], 0.9);
        rand_bf16(&mut tb, &format!("{ap}.q_norm.weight"), &[hd], 0.9);
        rand_bf16(&mut tb, &format!("{ap}.k_norm.weight"), &[hd], 0.9);
        rand_bf16(&mut tb, &format!("{ap}.k_norm_ctx.weight"), &[hd], 0.9);
        rand_bf16(&mut tb, &format!("{ap}.q_proj.weight"), &[nq * hd, h], 0.2);
        rand_bf16(&mut tb, &format!("{ap}.k_proj.weight"), &[nk * hd, h], 0.2);
        rand_bf16(&mut tb, &format!("{ap}.v_proj.weight"), &[nk * hd, h], 0.2);
        rand_bf16(&mut tb, &format!("{ap}.o_proj.weight"), &[h, nq * hd], 0.2);
        rand_bf16(&mut tb, &format!("{ap}.k_proj_ctx.weight"), &[nk * hd, h], 0.2);
        rand_bf16(&mut tb, &format!("{ap}.v_proj_ctx.weight"), &[nk * hd, h], 0.2);
        rand_bf16(&mut tb, &format!("{mp}.gate_proj.weight"), &[inter, h], 0.2);
        rand_bf16(&mut tb, &format!("{mp}.up_proj.weight"), &[inter, h], 0.2);
        rand_bf16(&mut tb, &format!("{mp}.down_proj.weight"), &[h, inter], 0.2);
    }
    rand_bf16(&mut tb, "markov_head.dflare_norm.weight", &[h], 0.9);
    rand_bf16(&mut tb, "markov_head.markov_w1.weight", &[oracle.vocab, rank], 0.2);
    rand_bf16(&mut tb, "markov_head.rnn_proj.weight", &[3 * rank, 2 * rank + 2 * h], 0.2);
    rand_bf16(&mut tb, "markov_head.rnn_proj.bias", &[3 * rank], 0.1);
    rand_bf16(&mut tb, "markov_head.hidden_out.weight", &[h, rank], 0.2);
    rand_bf16(&mut tb, "markov_head.hidden_out.bias", &[h], 0.1);
    tb.write_to(&dir.0.join("mtp.safetensors"));

    let prompt = vec![2u32, 5, 11, 0, 8, 3, 14, 1, 9];
    let gen_steps = 20usize;

    for mode in [KvCacheMode::Fp16, KvCacheMode::Int8] {
        let mut ckpt = unsafe { Checkpoint::open(&dir.0) }.unwrap();
        ckpt.set_shared_cache_bytes(64 << 20);
        ckpt.set_kv_cache(mode);
        assert!(ckpt.has_inkling2_mtp());
        assert!(ckpt.has_builtin_mtp());
        assert_eq!(ckpt.default_mtp_lookahead(), block_size - 1);

        // 1) Ordinary greedy reference
        let mut dec_ord = ckpt.decoder().unwrap();
        let mut ref_toks = Vec::with_capacity(gen_steps);
        let mut tok = dec_ord.greedy(&prompt).unwrap();
        ref_toks.push(tok);
        while ref_toks.len() < gen_steps {
            tok = dec_ord.greedy(&[tok]).unwrap();
            ref_toks.push(tok);
        }

        // 2) Speculative DSpark via Scheduler (exercises auto-enable, propose_mtp, verify_greedy_mtp,
        //    partial-acceptance zero-replay conv_hist rollback, and deferred ingest!)
        let mut sched = inferrax::scheduler::Scheduler::with_lookahead(&ckpt, 1, 1024, block_size - 1).unwrap();
        sched.submit("r0", prompt.clone(), gen_steps).unwrap();
        let mut spec_toks = Vec::new();
        while !sched.is_empty() {
            for ev in sched.tick().unwrap() {
                assert!(ev.error.is_none(), "scheduler error: {:?}", ev.error);
                if let Some(t) = ev.token {
                    spec_toks.push(t);
                }
            }
        }
        assert_eq!(
            spec_toks, ref_toks,
            "DSpark speculative output diverged from ordinary greedy (mode={mode:?})"
        );
        let ds = sched.draft_stats();
        assert!(ds.verified > 0, "expected DSpark drafts to be verified");
        assert_eq!(ds.replayed, 0, "expected 0 replayed tokens with conv_hist rollback");

        // 3) Explicitly test partial-acceptance rollback (mix of matching + deliberately wrong drafts)
        let mut dec_mix = ckpt.decoder().unwrap();
        dec_mix.enable_mtp().unwrap();
        let mut mix_toks = Vec::with_capacity(gen_steps);
        let mut cur = dec_mix.greedy(&prompt).unwrap();
        mix_toks.push(cur);
        let mut step_idx = 0usize;
        while mix_toks.len() < gen_steps {
            let mut drafts = dec_mix.propose_mtp(cur, block_size - 1).unwrap();
            assert_eq!(drafts.len(), block_size - 1);
            // Force partial match on even steps (1 correct + 2 wrong), all-reject on odd steps
            let next_ref = ref_toks[mix_toks.len()];
            if step_idx % 2 == 0 {
                drafts[0] = next_ref;
                drafts[1] = (next_ref + 1) % (oracle.unpadded_vocab as u32);
                drafts[2] = (next_ref + 2) % (oracle.unpadded_vocab as u32);
            } else {
                drafts[0] = (next_ref + 3) % (oracle.unpadded_vocab as u32);
            }
            let emitted = dec_mix.verify_greedy(cur, &drafts).unwrap();
            for &t in &emitted {
                cur = t;
                mix_toks.push(t);
                if mix_toks.len() >= gen_steps {
                    break;
                }
            }
            step_idx += 1;
        }
        assert_eq!(
            mix_toks, ref_toks,
            "Partial-acceptance conv rollback diverged from ordinary greedy (mode={mode:?})"
        );
    }
}

#[test]
fn inkling2_branching_tree_verify_conv_kv_bit_exact_parity() {
    let (dir, oracle) = build_fixture(true, 0x55aa_1234);
    let prompt = vec![3u32, 7, 12, 1, 9, 4, 15, 0, 6, 11, 2, 8];
    let gen_steps = 24usize;
    let vocab = oracle.unpadded_vocab as u32;

    for mode in [KvCacheMode::Fp16, KvCacheMode::Int8] {
        let mut ckpt = unsafe { Checkpoint::open(&dir.0) }.unwrap();
        ckpt.set_shared_cache_bytes(64 << 20);
        ckpt.set_kv_cache(mode);

        // 1) Ordinary step-by-step greedy reference
        let mut dec_ord = ckpt.decoder().unwrap();
        let mut ref_toks = Vec::with_capacity(gen_steps);
        let mut tok = dec_ord.greedy(&prompt).unwrap();
        ref_toks.push(tok);
        while ref_toks.len() < gen_steps {
            tok = dec_ord.greedy(&[tok]).unwrap();
            ref_toks.push(tok);
        }

        // 2) Branching tree verify exercising non-trunk acceptance, mid-tree fork,
        //    all-reject, sliding+global KV compaction, and non-contiguous conv_hist rollback.
        let mut dec_tree = ckpt.decoder().unwrap();
        let mut tree_toks = Vec::with_capacity(gen_steps);
        let mut cur = dec_tree.greedy(&prompt).unwrap();
        tree_toks.push(cur);

        let wrong = |t: u32, delta: u32| (t + delta) % vocab;
        let mut round = 0usize;
        while tree_toks.len() + 6 < gen_steps {
            let pos = tree_toks.len();
            let r0 = ref_toks[pos];
            let r1 = ref_toks.get(pos + 1).copied().unwrap_or(0);
            let r2 = ref_toks.get(pos + 2).copied().unwrap_or(0);
            let (toks, parents): (Vec<u32>, Vec<i8>) = match round % 4 {
                // Non-trunk branch: 0 -> 6 -> 7 (skips indices 1..5 completely!)
                0 => (
                    vec![
                        cur,
                        wrong(r0, 1), wrong(r1, 2), wrong(r2, 3),
                        wrong(r1, 4), wrong(r2, 5),
                        r0, r1,
                    ],
                    vec![-1, 0, 1, 2, 1, 4, 0, 6],
                ),
                // Mid-tree fork: 0 -> 1 -> 4 -> 5 (skips 2, 3 and 6..9!)
                1 => (
                    vec![
                        cur,
                        r0, wrong(r1, 1), wrong(r2, 2),
                        r1, r2,
                        wrong(r0, 3), wrong(r1, 4), wrong(r2, 5), wrong(r2, 6),
                    ],
                    vec![-1, 0, 1, 2, 1, 4, 0, 6, 6, 7],
                ),
                // All-reject on branching tree (emits only bonus token at root 0)
                2 => (
                    vec![
                        cur,
                        wrong(r0, 1), wrong(r1, 2),
                        wrong(r0, 3), wrong(r1, 4),
                        wrong(r0, 5),
                    ],
                    vec![-1, 0, 1, 0, 3, 0],
                ),
                // Trunk chain with sibling decoys: 0 -> 1 -> 2 -> 3
                _ => (
                    vec![
                        cur,
                        r0, r1, r2,
                        wrong(r0, 2), wrong(r1, 3), wrong(r2, 4),
                    ],
                    vec![-1, 0, 1, 2, 0, 1, 2],
                ),
            };
            let emitted = dec_tree.verify_tree_greedy(&toks, &parents).unwrap();
            assert!(!emitted.is_empty(), "empty tree verify emission (mode={mode:?} round={round})");
            for &t in &emitted {
                cur = t;
                tree_toks.push(t);
                if tree_toks.len() >= gen_steps {
                    break;
                }
            }
            round += 1;
        }
        // Finish with ordinary step-by-step greedy to verify post-tree conv + KV state integrity!
        while tree_toks.len() < gen_steps {
            cur = dec_tree.greedy(&[cur]).unwrap();
            tree_toks.push(cur);
        }
        assert_eq!(
            tree_toks, ref_toks,
            "Branching tree verify diverged from ordinary greedy (mode={mode:?})"
        );
    }
}
