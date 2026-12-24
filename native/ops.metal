// ============================================================================
// Modular, Model-Agnostic Metal Primitives Layer (`ops_*`)
// Composable single-command-buffer kernels shared across architectures
// (Inkling-2 / Inkling-2-Mini, Qwen, Mistral, and future models).
// Works identically on Metal 4.1 (Apple10 NAX) and Metal 3.2 (M1-M4).
// ============================================================================

// Coalesced float4 device-to-device copy inside compute encoder (avoids blit switches & slab re-binds).
kernel void ops_copy_f32(device const float4 *src [[buffer(0)]],
                         device float4 *dst [[buffer(1)]],
                         constant uint &n4 [[buffer(2)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid < n4) dst[gid] = src[gid];
}

struct OpsDenseParams {
    uint count;
    uint rows;
    uint cols;
    uint pad;
};

// Fast decode dense BF16 matvec for small K (cols <= 128, cols % 4 == 0, count <= 4):
// 128 rows per TG sharing cached input vector x in threadgroup memory (zero simd_sum needed).
kernel void ops_dense_bf16_smallk(device const float *x [[buffer(0)]],
                                  device const ushort *w [[buffer(1)]],
                                  device float *y [[buffer(2)]],
                                  constant OpsDenseParams &p [[buffer(3)]],
                                  uint2 tgid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float xs[128];
    uint t = tgid.y;
    if (t >= p.count) return;
    if (tid < p.cols) xs[tid] = x[ulong(t) * p.cols + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row = tgid.x * 128u + tid;
    if (row >= p.rows) return;
    device const ushort4 *w4 = reinterpret_cast<device const ushort4 *>(w + ulong(row) * p.cols);
    float acc = 0.0f;
    uint n4 = p.cols >> 2;
    for (uint j = 0u; j < n4; ++j) {
        ushort4 bw = w4[j];
        float4 fw = float4(unpack_bf16_1(bw.x), unpack_bf16_1(bw.y),
                           unpack_bf16_1(bw.z), unpack_bf16_1(bw.w));
        uint o = j * 4u;
        acc += dot(fw, float4(xs[o], xs[o + 1u], xs[o + 2u], xs[o + 3u]));
    }
    y[ulong(t) * p.rows + row] = acc;
}

// Tiled prefill dense BF16 GEMM: 4 rows x up to 8 tokens per TG (pure register scalars, zero stack spill!).
kernel void ops_dense_bf16_gemm_tiled(device const float *x [[buffer(0)]],
                                      device const ushort *w [[buffer(1)]],
                                      device float *y [[buffer(2)]],
                                      constant OpsDenseParams &p [[buffer(3)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    uint row = tgid.x * 4u + sg;
    uint t0 = tgid.y * 8u;
    if (row >= p.rows || t0 >= p.count) return;
    uint nt = min(8u, p.count - t0);
    uint n4 = p.cols >> 2;
    device const ushort4 *w4 = reinterpret_cast<device const ushort4 *>(w + ulong(row) * p.cols);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    ulong b0 = ulong(t0 + 0u) * n4;
    ulong b1 = ulong(t0 + 1u) * n4;
    ulong b2 = ulong(t0 + 2u) * n4;
    ulong b3 = ulong(t0 + 3u) * n4;
    ulong b4 = ulong(t0 + 4u) * n4;
    ulong b5 = ulong(t0 + 5u) * n4;
    ulong b6 = ulong(t0 + 6u) * n4;
    ulong b7 = ulong(t0 + 7u) * n4;
    for (uint j = lane; j < n4; j += 32u) {
        ushort4 bw = w4[j];
        float4 fw = float4(unpack_bf16_1(bw.x), unpack_bf16_1(bw.y),
                           unpack_bf16_1(bw.z), unpack_bf16_1(bw.w));
        a0 += dot(fw, x4[b0 + j]);
        if (nt > 1u) a1 += dot(fw, x4[b1 + j]);
        if (nt > 2u) a2 += dot(fw, x4[b2 + j]);
        if (nt > 3u) a3 += dot(fw, x4[b3 + j]);
        if (nt > 4u) a4 += dot(fw, x4[b4 + j]);
        if (nt > 5u) a5 += dot(fw, x4[b5 + j]);
        if (nt > 6u) a6 += dot(fw, x4[b6 + j]);
        if (nt > 7u) a7 += dot(fw, x4[b7 + j]);
    }
    a0 = simd_sum(a0); if (lane == 0u) y[ulong(t0 + 0u) * p.rows + row] = a0;
    if (nt > 1u) { a1 = simd_sum(a1); if (lane == 0u) y[ulong(t0 + 1u) * p.rows + row] = a1; }
    if (nt > 2u) { a2 = simd_sum(a2); if (lane == 0u) y[ulong(t0 + 2u) * p.rows + row] = a2; }
    if (nt > 3u) { a3 = simd_sum(a3); if (lane == 0u) y[ulong(t0 + 3u) * p.rows + row] = a3; }
    if (nt > 4u) { a4 = simd_sum(a4); if (lane == 0u) y[ulong(t0 + 4u) * p.rows + row] = a4; }
    if (nt > 5u) { a5 = simd_sum(a5); if (lane == 0u) y[ulong(t0 + 5u) * p.rows + row] = a5; }
    if (nt > 6u) { a6 = simd_sum(a6); if (lane == 0u) y[ulong(t0 + 6u) * p.rows + row] = a6; }
    if (nt > 7u) { a7 = simd_sum(a7); if (lane == 0u) y[ulong(t0 + 7u) * p.rows + row] = a7; }
}

// Fused MessageController forget+gain BF16 projection + tanh gate blend:
// out[t, d] = (1 - tanh(dot(fw[d], hid[t]))) * x[t, d] + tanh(dot(gw[d], hid[t])) * msg[t, d].
// Eliminates 2 matmul dispatches + 2 intermediate buffer round-trips per controller!
kernel void ops_message_gate_proj_apply(device const float *x [[buffer(0)]],
                                        device const float *msg [[buffer(1)]],
                                        device const float *hid [[buffer(2)]],
                                        device const ushort *forget_w [[buffer(3)]],
                                        device const ushort *gain_w [[buffer(4)]],
                                        device float *out [[buffer(5)]],
                                        constant OpsDenseParams &p [[buffer(6)]],
                                        uint2 tgid [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float zs[128];
    uint t = tgid.y;
    if (t >= p.count) return;
    if (tid < p.cols) zs[tid] = hid[ulong(t) * p.cols + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row = tgid.x * 128u + tid;
    if (row >= p.rows) return;
    device const ushort4 *fw4 = reinterpret_cast<device const ushort4 *>(forget_w + ulong(row) * p.cols);
    device const ushort4 *gw4 = reinterpret_cast<device const ushort4 *>(gain_w + ulong(row) * p.cols);
    float f = 0.0f, g = 0.0f;
    uint n4 = p.cols >> 2;
    for (uint j = 0u; j < n4; ++j) {
        uint o = j * 4u;
        float4 zv = float4(zs[o], zs[o + 1u], zs[o + 2u], zs[o + 3u]);
        ushort4 fb = fw4[j];
        ushort4 gb = gw4[j];
        f += dot(float4(unpack_bf16_1(fb.x), unpack_bf16_1(fb.y), unpack_bf16_1(fb.z), unpack_bf16_1(fb.w)), zv);
        g += dot(float4(unpack_bf16_1(gb.x), unpack_bf16_1(gb.y), unpack_bf16_1(gb.z), unpack_bf16_1(gb.w)), zv);
    }
    ulong idx = ulong(t) * p.rows + row;
    out[idx] = (1.0f - tanh(f)) * x[idx] + tanh(g) * msg[idx];
}

struct OpsNormParams {
    uint count;
    uint dim;
    uint has_gamma;
    uint has_resid;
    float eps;
    float norm_offset;
};

// RMSNorm (weighted or unweighted, optional residual add in-place before norm).
kernel void ops_rms_norm(device const float *x [[buffer(0)]],
                         device float *resid [[buffer(1)]],
                         device const float *gamma [[buffer(2)]],
                         device float *out [[buffer(3)]],
                         constant OpsNormParams &p [[buffer(4)]],
                         uint tgid [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[8];
    if (tgid >= p.count) return;
    ulong base = ulong(tgid) * p.dim;
    float sum = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        float v = x[base + i];
        if (p.has_resid != 0u) {
            v += resid[base + i];
            resid[base + i] = v;
        }
        sum += v * v;
    }
    sum = simd_sum(sum);
    if (lane == 0u) sm[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    if (sg == 0u) {
        total = simd_sum(lane < 8u ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = rsqrt(total / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (uint i = tid; i < p.dim; i += 256u) {
        float v = (p.has_resid != 0u) ? resid[base + i] : x[base + i];
        float g = (p.has_gamma != 0u) ? (gamma[i] + p.norm_offset) : 1.0f;
        out[base + i] = v * inv * g;
    }
}

struct OpsL2ClipParams {
    uint count;
    uint n_heads;
    uint head_dim;
    uint has_scale;
    uint base_pos;
    float threshold;   // >0: L2 norm clip; <=0: unweighted RMSNorm over head_dim
    float eps;
    float log_floor;   // >0: multiply by 1 + log_alpha * ln(max((pos+1)/log_floor, 1))
    float log_alpha;
};

// Per-head fused optional learned scale + L2 norm clip (or unweighted RMSNorm) + optional log-length scale.
kernel void ops_l2_clip_scale(device float *buf [[buffer(0)]],
                              device const float *scale [[buffer(1)]],
                              constant OpsL2ClipParams &p [[buffer(2)]],
                              uint2 tgid [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.count) return;
    ulong base = (ulong(t) * p.n_heads + h) * p.head_dim;
    ulong sbase = ulong(h) * p.head_dim;

    float sq = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float v = buf[base + d];
        if (p.has_scale != 0u) v *= scale[sbase + d];
        sq += v * v;
    }
    sq = simd_sum(sq);

    float mult = 1.0f;
    if (p.threshold > 0.0f) {
        float norm = sqrt(sq);
        mult = min(p.threshold / (norm + 1e-6f), 1.0f);
    } else {
        mult = rsqrt(sq / float(p.head_dim) + p.eps);
    }
    if (p.log_floor > 0.0f) {
        float ratio = float(p.base_pos + t + 1u) / p.log_floor;
        if (ratio > 1.0f) {
            mult *= (1.0f + p.log_alpha * log(ratio));
        }
    }
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float v = buf[base + d];
        if (p.has_scale != 0u) v *= scale[sbase + d];
        buf[base + d] = v * mult;
    }
}

struct OpsConvParams {
    uint count;
    uint channels;
    uint n_heads;     // used by dynamic short conv (head_dim = channels / n_heads)
    uint has_resid;
    float inv_scale;  // 1/sqrt(5) for static k=4, 1/3 for dynamic k=4
};

// Static causal depthwise k=4 ShortConvolution with rolling [3, channels] state,
// skip connection, inv_scale, and optional residual add.
// Weight layout: [channels, 4] where w[c*4 + 0] multiplies oldest tap (t-3), w[c*4 + 3] multiplies x[t].
kernel void ops_short_conv(device const float *x [[buffer(0)]],
                           device const float *weight [[buffer(1)]],
                           device float *state [[buffer(2)]],
                           device const float *resid [[buffer(3)]],
                           device float *out [[buffer(4)]],
                           constant OpsConvParams &p [[buffer(5)]],
                           uint c [[thread_position_in_grid]]) {
    if (c >= p.channels) return;
    float w0 = weight[ulong(c) * 4u + 0u];
    float w1 = weight[ulong(c) * 4u + 1u];
    float w2 = weight[ulong(c) * 4u + 2u];
    float w3 = weight[ulong(c) * 4u + 3u];
    float s0 = state[0u * p.channels + c];
    float s1 = state[1u * p.channels + c];
    float s2 = state[2u * p.channels + c];

    for (uint t = 0u; t < p.count; ++t) {
        ulong off = ulong(t) * p.channels + c;
        float xt = x[off];
        float y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * p.inv_scale;
        if (p.has_resid != 0u) {
            y += resid[off];
        }
        out[off] = y;
        s0 = s1;
        s1 = s2;
        s2 = xt;
    }
    state[0u * p.channels + c] = s0;
    state[1u * p.channels + c] = s1;
    state[2u * p.channels + c] = s2;
}

// Dynamic causal depthwise k=4 ShortConvolution (Inkling-2 global layers).
// static_w layout: [4, channels] (lag 0..3 x channels); dyn_w layout: [count, n_heads, 4].
// Exact Inkling-2 lag order: lag 0 -> x[t], lag 1 -> x[t-1], lag 2 -> x[t-2], lag 3 -> x[t-3].
kernel void ops_dyn_short_conv(device const float *x [[buffer(0)]],
                               device const float *static_w [[buffer(1)]],
                               device const float *dyn_w [[buffer(2)]],
                               device float *state [[buffer(3)]],
                               device float *out [[buffer(4)]],
                               constant OpsConvParams &p [[buffer(5)]],
                               uint c [[thread_position_in_grid]]) {
    if (c >= p.channels) return;
    uint hd = p.channels / p.n_heads;
    uint h = c / hd;
    float sw0 = static_w[0u * p.channels + c];
    float sw1 = static_w[1u * p.channels + c];
    float sw2 = static_w[2u * p.channels + c];
    float sw3 = static_w[3u * p.channels + c];
    float s0 = state[0u * p.channels + c]; // t-3
    float s1 = state[1u * p.channels + c]; // t-2
    float s2 = state[2u * p.channels + c]; // t-1

    for (uint t = 0u; t < p.count; ++t) {
        ulong off = ulong(t) * p.channels + c;
        ulong doff = (ulong(t) * p.n_heads + h) * 4u;
        float xt = x[off];
        float y = (xt * (sw0 + dyn_w[doff + 0u])
                 + s2 * (sw1 + dyn_w[doff + 1u])
                 + s1 * (sw2 + dyn_w[doff + 2u])
                 + s0 * (sw3 + dyn_w[doff + 3u])
                 + xt) * p.inv_scale;
        out[off] = y;
        s0 = s1;
        s1 = s2;
        s2 = xt;
    }
    state[0u * p.channels + c] = s0;
    state[1u * p.channels + c] = s1;
    state[2u * p.channels + c] = s2;
}

struct OpsAttnResParams {
    uint count;
    uint dim;
    uint n_blocks;         // number of completed blocks in `blocks` (0..16)
    uint has_partial;      // 1 = include `partial` as last state (total S = n_blocks + 1); 0 = only `blocks` (S = n_blocks)
    uint n_queries;        // 1..4
    uint normalize_values; // 1 = mix normalized keys, 0 = mix raw states
    uint pre_normalized;   // 1 = states are already unweighted-RMSNorm'd (e.g. loop message bank)
    float eps;
};

// Reusable Block Attention Residual (also serves Inkling-2 loop message retrieval).
// `blocks` holds [n_blocks, count, dim]; `partial` holds [count, dim] (if has_partial=1).
// `queries` holds [n_queries, dim]; `out` holds [n_queries, count, dim].
kernel void ops_attn_residual(device const float *blocks [[buffer(0)]],
                              device const float *partial [[buffer(1)]],
                              device const float *queries [[buffer(2)]],
                              device float *out [[buffer(3)]],
                              constant OpsAttnResParams &p [[buffer(4)]],
                              uint t [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[8];
    threadgroup float inv_s[20];
    threadgroup float w_qs[4][20];
    if (t >= p.count) return;
    uint S = p.n_blocks + p.has_partial;
    if (S == 0u || S > 20u) return;
    ulong block_stride = ulong(p.count) * p.dim;
    ulong tok_off = ulong(t) * p.dim;

    // 1) Compute unweighted RMSNorm inverse-rms per state s in 0..S-1
    for (uint s = 0u; s < S; ++s) {
        if (p.pre_normalized != 0u) {
            if (tid == 0u) inv_s[s] = 1.0f;
            continue;
        }
        device const float *src = (s < p.n_blocks)
            ? (blocks + ulong(s) * block_stride + tok_off)
            : (partial + tok_off);
        float sq = 0.0f;
        for (uint d = tid; d < p.dim; d += 256u) {
            float v = src[d];
            sq += v * v;
        }
        sq = simd_sum(sq);
        if (lane == 0u) sm[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 8u ? sm[lane] : 0.0f);
            if (lane == 0u) inv_s[s] = rsqrt(tot / float(p.dim) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (p.pre_normalized != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2) Compute dot(Q[q], K[s]) * rsqrt(dim) and softmax over s for each q in 0..n_queries-1
    float scale = rsqrt(float(p.dim));
    for (uint q = 0u; q < p.n_queries; ++q) {
        device const float *qptr = queries + ulong(q) * p.dim;
        for (uint s = 0u; s < S; ++s) {
            device const float *src = (s < p.n_blocks)
                ? (blocks + ulong(s) * block_stride + tok_off)
                : (partial + tok_off);
            float dotv = 0.0f;
            for (uint d = tid; d < p.dim; d += 256u) {
                dotv += qptr[d] * src[d];
            }
            dotv = simd_sum(dotv);
            if (lane == 0u) sm[sg] = dotv;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum(lane < 8u ? sm[lane] : 0.0f);
                if (lane == 0u) w_qs[q][s] = tot * inv_s[s] * scale;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            float mx = w_qs[q][0];
            for (uint s = 1u; s < S; ++s) mx = max(mx, w_qs[q][s]);
            float denom = 0.0f;
            for (uint s = 0u; s < S; ++s) {
                float e = exp(w_qs[q][s] - mx);
                w_qs[q][s] = e;
                denom += e;
            }
            float inv_d = 1.0f / denom;
            for (uint s = 0u; s < S; ++s) {
                float w = w_qs[q][s] * inv_d;
                if (p.normalize_values != 0u) w *= inv_s[s];
                w_qs[q][s] = w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3) Weighted combination out[q, t, d] = sum_s w_qs[q][s] * src_s[d]
    for (uint q = 0u; q < p.n_queries; ++q) {
        device float *dst = out + ulong(q) * block_stride + tok_off;
        for (uint d = tid; d < p.dim; d += 256u) {
            float acc = 0.0f;
            for (uint s = 0u; s < S; ++s) {
                device const float *src = (s < p.n_blocks)
                    ? (blocks + ulong(s) * block_stride + tok_off)
                    : (partial + tok_off);
                acc += w_qs[q][s] * src[d];
            }
            dst[d] = acc;
        }
    }
}

// Concatenate [rms_norm_unweighted(x), rms_norm_unweighted(msg)] -> pair[count, 2*dim].
kernel void ops_message_pair_norm(device const float *x [[buffer(0)]],
                                  device const float *msg [[buffer(1)]],
                                  device float *pair [[buffer(2)]],
                                  constant OpsNormParams &p [[buffer(3)]],
                                  uint t [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm_x[8], sm_m[8];
    if (t >= p.count) return;
    ulong base = ulong(t) * p.dim;
    float sx = 0.0f, smv = 0.0f;
    for (uint d = tid; d < p.dim; d += 256u) {
        float vx = x[base + d];
        float vm = msg[base + d];
        sx += vx * vx;
        smv += vm * vm;
    }
    sx = simd_sum(sx);
    smv = simd_sum(smv);
    if (lane == 0u) { sm_x[sg] = sx; sm_m[sg] = smv; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tx = simd_sum(lane < 8u ? sm_x[lane] : 0.0f);
        float tm = simd_sum(lane < 8u ? sm_m[lane] : 0.0f);
        if (lane == 0u) {
            sm_x[0] = rsqrt(tx / float(p.dim) + p.eps);
            sm_m[0] = rsqrt(tm / float(p.dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ix = sm_x[0], im = sm_m[0];
    ulong pbase = ulong(t) * (2u * p.dim);
    for (uint d = tid; d < p.dim; d += 256u) {
        pair[pbase + d] = x[base + d] * ix;
        pair[pbase + p.dim + d] = msg[base + d] * im;
    }
}

// Apply message gate: out[i] = (1 - tanh(forget[i])) * x[i] + tanh(gain[i]) * msg[i].
kernel void ops_message_gate_apply(device const float *x [[buffer(0)]],
                                   device const float *msg [[buffer(1)]],
                                   device const float *forget [[buffer(2)]],
                                   device const float *gain [[buffer(3)]],
                                   device float *out [[buffer(4)]],
                                   constant uint &total [[buffer(5)]],
                                   uint gid [[thread_position_in_grid]]) {
    if (gid >= total) return;
    float f = tanh(forget[gid]);
    float g = tanh(gain[gid]);
    out[gid] = (1.0f - f) * x[gid] + g * msg[gid];
}

// Elementwise sigmoid gate multiply: out[i] = x[i] * sigmoid(gate[i]).
kernel void ops_sigmoid_gate_mul(device float *x [[buffer(0)]],
                                 device const float *gate [[buffer(1)]],
                                 constant uint &total [[buffer(2)]],
                                 uint gid [[thread_position_in_grid]]) {
    if (gid >= total) return;
    float g = gate[gid];
    x[gid] = x[gid] / (1.0f + exp(-g));
}

// ============================================================================
// Unified GQA + Sliding Window + Banded Relative Bias + Attention Sink
// + FP16 / INT8 KV Cache (`ops_kv_write`, `ops_attn_flash`, `ops_attn_split_*`)
// ============================================================================

struct OpsAttnParams {
    uint count;        // query length M
    uint base_pos;     // logical position of query 0
    uint nq;           // query heads
    uint nk;           // kv heads
    uint head_dim;     // e.g. 128
    uint kv_cap;       // allocated slots in KV buffer (sliding_window if sliding > 0 else max_ctx)
    uint sliding;      // 0 = full causal; >0 = sliding window ring size
    uint d_rel;        // 0 = no relative bias; e.g. 16 for Inkling-2
    uint rel_extent;   // e.g. 1024
    uint has_sink;     // 1 = per-query-head sink logit
    uint has_gate;     // 1 = fuse out * sigmoid(gate)
    uint kv_int8;      // 0 = FP16 KV; 1 = per-head symmetric INT8 KV + half scale
    float scale;       // rsqrt(head_dim)
    uint splits;       // split-K partitions for long-context decode
};

// Write K and V for `count` tokens into FP16 or INT8 KV cache (linear or sliding ring).
// FP16 layout: k_buf / v_buf are `half[kv_cap, nk, head_dim]`.
// INT8 layout: k_buf / v_buf are `char[kv_cap, nk, head_dim]`, k_sc / v_sc are `half[kv_cap, nk]`.
kernel void ops_kv_write(device const float *k_in [[buffer(0)]],
                         device const float *v_in [[buffer(1)]],
                         device uchar *k_cache [[buffer(2)]],
                         device uchar *v_cache [[buffer(3)]],
                         device half *k_scales [[buffer(4)]],
                         device half *v_scales [[buffer(5)]],
                         constant OpsAttnParams &p [[buffer(6)]],
                         uint2 tgid [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint kh = tgid.x;
    uint t = tgid.y;
    if (kh >= p.nk || t >= p.count) return;
    uint pos = p.base_pos + t;
    uint slot = (p.sliding > 0u) ? (pos % p.sliding) : pos;
    if (slot >= p.kv_cap) return;
    ulong src_off = (ulong(t) * p.nk + kh) * p.head_dim;
    ulong dst_off = (ulong(slot) * p.nk + kh) * p.head_dim;

    if (p.kv_int8 == 0u) {
        device half *kd = reinterpret_cast<device half *>(k_cache) + dst_off;
        device half *vd = reinterpret_cast<device half *>(v_cache) + dst_off;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            kd[d] = half(clamp(k_in[src_off + d], -65504.0f, 65504.0f));
            vd[d] = half(clamp(v_in[src_off + d], -65504.0f, 65504.0f));
        }
    } else {
        float kmax = 0.0f, vmax = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            kmax = max(kmax, fabs(k_in[src_off + d]));
            vmax = max(vmax, fabs(v_in[src_off + d]));
        }
        kmax = simd_max(kmax);
        vmax = simd_max(vmax);
        float ks = (kmax > 0.0f) ? (kmax / 127.0f) : 1.0f;
        float vs = (vmax > 0.0f) ? (vmax / 127.0f) : 1.0f;
        float iks = (kmax > 0.0f) ? (127.0f / kmax) : 0.0f;
        float ivs = (vmax > 0.0f) ? (127.0f / vmax) : 0.0f;
        if (lane == 0u) {
            k_scales[ulong(slot) * p.nk + kh] = half(ks);
            v_scales[ulong(slot) * p.nk + kh] = half(vs);
        }
        device char *kd = reinterpret_cast<device char *>(k_cache) + dst_off;
        device char *vd = reinterpret_cast<device char *>(v_cache) + dst_off;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            kd[d] = char(rint(clamp(k_in[src_off + d] * iks, -127.0f, 127.0f)));
            vd[d] = char(rint(clamp(v_in[src_off + d] * ivs, -127.0f, 127.0f)));
        }
    }
}

// Single-pass online FlashAttention (1 SIMD = 32 lanes per (query_pos, query_head)).
// Handles arbitrary head_dim <= 256 (1..8 elements/lane), sliding window, fused relative
// position bias, attention sink, FP16 or INT8 KV cache, and fused output sigmoid gate.
kernel void ops_attn_flash(device const float *q_buf [[buffer(0)]],
                           device const uchar *k_cache [[buffer(1)]],
                           device const uchar *v_cache [[buffer(2)]],
                           device const half *k_scales [[buffer(3)]],
                           device const half *v_scales [[buffer(4)]],
                           device const float *rel_q [[buffer(5)]],
                           device const float *rel_proj [[buffer(6)]],
                           device const float *sinks [[buffer(7)]],
                           device const float *gate [[buffer(8)]],
                           device float *out [[buffer(9)]],
                           constant OpsAttnParams &p [[buffer(10)]],
                           uint2 tgid [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.nq || t >= p.count) return;
    uint kh = h / (p.nq / p.nk);
    uint qpos = p.base_pos + t;
    uint k_start = (p.sliding > 0u && qpos + 1u > p.sliding) ? (qpos + 1u - p.sliding) : 0u;
    uint k_end = qpos + 1u;

    ulong qoff = (ulong(t) * p.nq + h) * p.head_dim;
    float qv[8] = {};
    float acc[8] = {};
    uint elems = (p.head_dim + 31u) / 32u;
    for (uint e = 0u; e < elems; ++e) {
        uint d = e * 32u + lane;
        if (d < p.head_dim) qv[e] = q_buf[qoff + d] * p.scale;
    }

    // Load relative query vector (d_rel <= 32, typically 16) into lane register for fast simd_sum.
    float rq_lane = 0.0f;
    if (p.d_rel > 0u && lane < p.d_rel) {
        rq_lane = rel_q[(ulong(t) * p.nq + h) * p.d_rel + lane];
    }

    float m_val = -1e30f;
    float l_val = 0.0f;
    if (p.has_sink != 0u) {
        m_val = sinks[ulong(t) * p.nq + h];
        l_val = 1.0f;
    }

    device const half *kh_base = reinterpret_cast<device const half *>(k_cache);
    device const half *vh_base = reinterpret_cast<device const half *>(v_cache);
    device const char *ki_base = reinterpret_cast<device const char *>(k_cache);
    device const char *vi_base = reinterpret_cast<device const char *>(v_cache);

    for (uint kp = k_start; kp < k_end; ++kp) {
        uint slot = (p.sliding > 0u) ? (kp % p.sliding) : kp;
        ulong koff = (ulong(slot) * p.nk + kh) * p.head_dim;
        float dot_qk = 0.0f;
        float vs_val = 1.0f;
        if (p.kv_int8 == 0u) {
            for (uint e = 0u; e < elems; ++e) {
                uint d = e * 32u + lane;
                if (d < p.head_dim) dot_qk += qv[e] * float(kh_base[koff + d]);
            }
        } else {
            float ks = float(k_scales[ulong(slot) * p.nk + kh]);
            vs_val = float(v_scales[ulong(slot) * p.nk + kh]);
            for (uint e = 0u; e < elems; ++e) {
                uint d = e * 32u + lane;
                if (d < p.head_dim) dot_qk += qv[e] * float(ki_base[koff + d]);
            }
            dot_qk *= ks;
        }
        float score = simd_sum(dot_qk);

        uint dist = qpos - kp;
        if (p.d_rel > 0u && dist < p.rel_extent) {
            float rb = (lane < p.d_rel) ? (rq_lane * rel_proj[ulong(lane) * p.rel_extent + dist]) : 0.0f;
            score += simd_sum(rb);
        }

        float m_new = max(m_val, score);
        float alpha = exp(m_val - m_new);
        float beta = exp(score - m_new);
        l_val = l_val * alpha + beta;
        float wv = beta * vs_val;
        if (p.kv_int8 == 0u) {
            for (uint e = 0u; e < elems; ++e) {
                uint d = e * 32u + lane;
                if (d < p.head_dim) acc[e] = acc[e] * alpha + wv * float(vh_base[koff + d]);
            }
        } else {
            for (uint e = 0u; e < elems; ++e) {
                uint d = e * 32u + lane;
                if (d < p.head_dim) acc[e] = acc[e] * alpha + wv * float(vi_base[koff + d]);
            }
        }
        m_val = m_new;
    }

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    for (uint e = 0u; e < elems; ++e) {
        uint d = e * 32u + lane;
        if (d < p.head_dim) {
            float v = acc[e] * inv_l;
            if (p.has_gate != 0u) {
                float g = gate[qoff + d];
                v /= (1.0f + exp(-g));
            }
            out[qoff + d] = v;
        }
    }
}

// Tiled FlashAttention for prefill (count >= 4, head_dim <= 128, head_dim % 4 == 0).
// 8 SIMDs (256 threads) per TG handle 16 flattened (t, h_local) queries sharing one KV head `kh`,
// cooperatively staging BK=32 K/V vectors into 16 KB threadgroup SRAM (16x less DRAM, 2x fewer barriers!).
kernel void ops_attn_flash_tiled(device const float *q_buf [[buffer(0)]],
                                 device const uchar *k_cache [[buffer(1)]],
                                 device const uchar *v_cache [[buffer(2)]],
                                 device const half *k_scales [[buffer(3)]],
                                 device const half *v_scales [[buffer(4)]],
                                 device const float *rel_q [[buffer(5)]],
                                 device const float *rel_proj [[buffer(6)]],
                                 device const float *sinks [[buffer(7)]],
                                 device const float *gate [[buffer(8)]],
                                 device float *out [[buffer(9)]],
                                 constant OpsAttnParams &p [[buffer(10)]],
                                 uint2 tgid [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half shK[32 * 128];
    threadgroup half shV[32 * 128];
    uint kh = tgid.y;
    if (kh >= p.nk) return;
    uint gqa = p.nq / p.nk;
    uint total_q = p.count * gqa;
    uint tile_q0 = tgid.x * 16u;
    if (tile_q0 >= total_q) return;
    uint hd4 = p.head_dim >> 2;

    uint first_t = tile_q0 / gqa;
    uint last_q = min(tile_q0 + 15u, total_q - 1u);
    uint last_t = last_q / gqa;
    uint first_qpos = p.base_pos + first_t;
    uint tile_k_lo = (p.sliding > 0u && first_qpos + 1u > p.sliding) ? (first_qpos + 1u - p.sliding) : 0u;
    uint tile_k_hi = p.base_pos + last_t + 1u;

    uint q0_flat = tile_q0 + sg * 2u;
    uint q1_flat = q0_flat + 1u;
    bool v0 = q0_flat < total_q;
    bool v1 = q1_flat < total_q;
    uint t0 = v0 ? (q0_flat / gqa) : 0u;
    uint h0 = v0 ? (kh * gqa + (q0_flat % gqa)) : 0u;
    uint t1 = v1 ? (q1_flat / gqa) : 0u;
    uint h1 = v1 ? (kh * gqa + (q1_flat % gqa)) : 0u;
    uint qpos0 = p.base_pos + t0;
    uint qpos1 = p.base_pos + t1;
    uint k_lo0 = (p.sliding > 0u && qpos0 + 1u > p.sliding) ? (qpos0 + 1u - p.sliding) : 0u;
    uint k_lo1 = (p.sliding > 0u && qpos1 + 1u > p.sliding) ? (qpos1 + 1u - p.sliding) : 0u;

    device const float4 *q4 = reinterpret_cast<device const float4 *>(q_buf);
    float4 qv0 = (v0 && lane < hd4) ? (q4[(ulong(t0) * p.nq + h0) * hd4 + lane] * p.scale) : float4(0.0f);
    float4 qv1 = (v1 && lane < hd4) ? (q4[(ulong(t1) * p.nq + h1) * hd4 + lane] * p.scale) : float4(0.0f);
    float rq0 = (v0 && p.d_rel > 0u && lane < p.d_rel) ? rel_q[(ulong(t0) * p.nq + h0) * p.d_rel + lane] : 0.0f;
    float rq1 = (v1 && p.d_rel > 0u && lane < p.d_rel) ? rel_q[(ulong(t1) * p.nq + h1) * p.d_rel + lane] : 0.0f;

    float m0 = (v0 && p.has_sink != 0u) ? sinks[ulong(t0) * p.nq + h0] : -1e30f;
    float l0 = (v0 && p.has_sink != 0u) ? 1.0f : 0.0f;
    float4 acc0 = float4(0.0f);

    float m1 = (v1 && p.has_sink != 0u) ? sinks[ulong(t1) * p.nq + h1] : -1e30f;
    float l1 = (v1 && p.has_sink != 0u) ? 1.0f : 0.0f;
    float4 acc1 = float4(0.0f);

    device const half4 *kh4 = reinterpret_cast<device const half4 *>(k_cache);
    device const half4 *vh4 = reinterpret_cast<device const half4 *>(v_cache);
    device const char4 *ki4 = reinterpret_cast<device const char4 *>(k_cache);
    device const char4 *vi4 = reinterpret_cast<device const char4 *>(v_cache);
    threadgroup half4 *shK4 = reinterpret_cast<threadgroup half4 *>(shK);
    threadgroup half4 *shV4 = reinterpret_cast<threadgroup half4 *>(shV);

    for (uint kb = tile_k_lo; kb < tile_k_hi; kb += 32u) {
        uint n_k = min(32u, tile_k_hi - kb);
        uint total_v = n_k * hd4;
        for (uint vi = tid; vi < total_v; vi += 256u) {
            uint j = vi / hd4;
            uint d4 = vi % hd4;
            uint kp = kb + j;
            uint slot = (p.sliding > 0u) ? (kp % p.sliding) : kp;
            ulong koff4 = (ulong(slot) * p.nk + kh) * hd4 + d4;
            if (p.kv_int8 == 0u) {
                shK4[j * hd4 + d4] = kh4[koff4];
                shV4[j * hd4 + d4] = vh4[koff4];
            } else {
                half ks = k_scales[ulong(slot) * p.nk + kh];
                half vs = v_scales[ulong(slot) * p.nk + kh];
                shK4[j * hd4 + d4] = half4(ki4[koff4]) * ks;
                shV4[j * hd4 + d4] = half4(vi4[koff4]) * vs;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0u; j < n_k; ++j) {
            uint kp = kb + j;
            float4 kv = (lane < hd4) ? float4(shK4[j * hd4 + lane]) : float4(0.0f);
            float4 vv = (lane < hd4) ? float4(shV4[j * hd4 + lane]) : float4(0.0f);
            if (v0 && kp >= k_lo0 && kp <= qpos0) {
                float sc = simd_sum(dot(qv0, kv));
                uint dist = qpos0 - kp;
                if (p.d_rel > 0u && dist < p.rel_extent) {
                    float rb = (lane < p.d_rel) ? (rq0 * rel_proj[ulong(lane) * p.rel_extent + dist]) : 0.0f;
                    sc += simd_sum(rb);
                }
                float mn = max(m0, sc);
                float a = exp(m0 - mn);
                float b = exp(sc - mn);
                l0 = l0 * a + b;
                acc0 = acc0 * a + vv * b;
                m0 = mn;
            }
            if (v1 && kp >= k_lo1 && kp <= qpos1) {
                float sc = simd_sum(dot(qv1, kv));
                uint dist = qpos1 - kp;
                if (p.d_rel > 0u && dist < p.rel_extent) {
                    float rb = (lane < p.d_rel) ? (rq1 * rel_proj[ulong(lane) * p.rel_extent + dist]) : 0.0f;
                    sc += simd_sum(rb);
                }
                float mn = max(m1, sc);
                float a = exp(m1 - mn);
                float b = exp(sc - mn);
                l1 = l1 * a + b;
                acc1 = acc1 * a + vv * b;
                m1 = mn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float4 *out4 = reinterpret_cast<device float4 *>(out);
    device const float4 *gate4 = reinterpret_cast<device const float4 *>(gate);
    if (v0 && lane < hd4) {
        ulong ooff4 = (ulong(t0) * p.nq + h0) * hd4 + lane;
        float4 res = acc0 * ((l0 > 0.0f) ? (1.0f / l0) : 0.0f);
        if (p.has_gate != 0u) {
            float4 g = gate4[ooff4];
            res /= (float4(1.0f) + exp(-g));
        }
        out4[ooff4] = res;
    }
    if (v1 && lane < hd4) {
        ulong ooff4 = (ulong(t1) * p.nq + h1) * hd4 + lane;
        float4 res = acc1 * ((l1 > 0.0f) ? (1.0f / l1) : 0.0f);
        if (p.has_gate != 0u) {
            float4 g = gate4[ooff4];
            res /= (float4(1.0f) + exp(-g));
        }
        out4[ooff4] = res;
    }
}

// Split-K FlashDecode partition kernel for long contexts (M <= 8, attend_len > 128).
// Vectorized half4 / char4 loads for head_dim % 4 == 0 (4x wider DRAM loads!).
kernel void ops_attn_split_decode(device const float *q_buf [[buffer(0)]],
                                  device const uchar *k_cache [[buffer(1)]],
                                  device const uchar *v_cache [[buffer(2)]],
                                  device const half *k_scales [[buffer(3)]],
                                  device const half *v_scales [[buffer(4)]],
                                  device const float *rel_q [[buffer(5)]],
                                  device const float *rel_proj [[buffer(6)]],
                                  device float2 *part_ml [[buffer(7)]],
                                  device float *part_o [[buffer(8)]],
                                  constant OpsAttnParams &p [[buffer(9)]],
                                  uint3 tgid [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    uint s = tgid.x;
    uint h = tgid.y;
    uint t = tgid.z;
    if (s >= p.splits || h >= p.nq || t >= p.count) return;
    uint kh = h / (p.nq / p.nk);
    uint qpos = p.base_pos + t;
    uint k_lo = (p.sliding > 0u && qpos + 1u > p.sliding) ? (qpos + 1u - p.sliding) : 0u;
    uint total_k = (qpos + 1u) - k_lo;
    uint chunk = (total_k + p.splits - 1u) / p.splits;
    uint k_start = k_lo + s * chunk;
    uint k_end = min(qpos + 1u, k_start + chunk);

    ulong pidx = (ulong(t) * p.nq + h) * p.splits + s;
    ulong po_off = pidx * p.head_dim;
    if (k_start >= k_end) {
        if (lane == 0u) part_ml[pidx] = float2(-1e30f, 0.0f);
        for (uint d = lane; d < p.head_dim; d += 32u) part_o[po_off + d] = 0.0f;
        return;
    }

    float rq_lane = 0.0f;
    if (p.d_rel > 0u && lane < p.d_rel) {
        rq_lane = rel_q[(ulong(t) * p.nq + h) * p.d_rel + lane];
    }

    if ((p.head_dim & 3u) == 0u && p.head_dim <= 256u) {
        uint hd4 = p.head_dim >> 2;
        uint elems4 = (hd4 + 31u) / 32u;
        device const float4 *q4 = reinterpret_cast<device const float4 *>(q_buf);
        ulong qoff4 = (ulong(t) * p.nq + h) * hd4;
        float4 qv[2] = {float4(0.0f), float4(0.0f)};
        float4 acc[2] = {float4(0.0f), float4(0.0f)};
        for (uint e = 0u; e < elems4; ++e) {
            uint d4 = e * 32u + lane;
            if (d4 < hd4) qv[e] = q4[qoff4 + d4] * p.scale;
        }
        float m_val = -1e30f;
        float l_val = 0.0f;
        device const half4 *kh4 = reinterpret_cast<device const half4 *>(k_cache);
        device const half4 *vh4 = reinterpret_cast<device const half4 *>(v_cache);
        device const char4 *ki4 = reinterpret_cast<device const char4 *>(k_cache);
        device const char4 *vi4 = reinterpret_cast<device const char4 *>(v_cache);
        for (uint kp = k_start; kp < k_end; ++kp) {
            uint slot = (p.sliding > 0u) ? (kp % p.sliding) : kp;
            ulong koff4 = (ulong(slot) * p.nk + kh) * hd4;
            float dot_qk = 0.0f;
            float vs_val = 1.0f;
            if (p.kv_int8 == 0u) {
                for (uint e = 0u; e < elems4; ++e) {
                    uint d4 = e * 32u + lane;
                    if (d4 < hd4) dot_qk += dot(qv[e], float4(kh4[koff4 + d4]));
                }
            } else {
                float ks = float(k_scales[ulong(slot) * p.nk + kh]);
                vs_val = float(v_scales[ulong(slot) * p.nk + kh]);
                for (uint e = 0u; e < elems4; ++e) {
                    uint d4 = e * 32u + lane;
                    if (d4 < hd4) dot_qk += dot(qv[e], float4(ki4[koff4 + d4]));
                }
                dot_qk *= ks;
            }
            float score = simd_sum(dot_qk);
            uint dist = qpos - kp;
            if (p.d_rel > 0u && dist < p.rel_extent) {
                float rb = (lane < p.d_rel) ? (rq_lane * rel_proj[ulong(lane) * p.rel_extent + dist]) : 0.0f;
                score += simd_sum(rb);
            }
            float m_new = max(m_val, score);
            float alpha = exp(m_val - m_new);
            float beta = exp(score - m_new);
            l_val = l_val * alpha + beta;
            float wv = beta * vs_val;
            if (p.kv_int8 == 0u) {
                for (uint e = 0u; e < elems4; ++e) {
                    uint d4 = e * 32u + lane;
                    if (d4 < hd4) acc[e] = acc[e] * alpha + float4(vh4[koff4 + d4]) * wv;
                }
            } else {
                for (uint e = 0u; e < elems4; ++e) {
                    uint d4 = e * 32u + lane;
                    if (d4 < hd4) acc[e] = acc[e] * alpha + float4(vi4[koff4 + d4]) * wv;
                }
            }
            m_val = m_new;
        }
        if (lane == 0u) part_ml[pidx] = float2(m_val, l_val);
        device float4 *po4 = reinterpret_cast<device float4 *>(part_o);
        ulong po_off4 = pidx * hd4;
        for (uint e = 0u; e < elems4; ++e) {
            uint d4 = e * 32u + lane;
            if (d4 < hd4) po4[po_off4 + d4] = acc[e];
        }
        return;
    }

    ulong qoff = (ulong(t) * p.nq + h) * p.head_dim;
    float qv[8] = {};
    float acc[8] = {};
    uint elems = (p.head_dim + 31u) / 32u;
    for (uint e = 0u; e < elems; ++e) {
        uint d = e * 32u + lane;
        if (d < p.head_dim) qv[e] = q_buf[qoff + d] * p.scale;
    }
    float m_val = -1e30f;
    float l_val = 0.0f;
    device const half *kh_base = reinterpret_cast<device const half *>(k_cache);
    device const half *vh_base = reinterpret_cast<device const half *>(v_cache);
    device const char *ki_base = reinterpret_cast<device const char *>(k_cache);
    device const char *vi_base = reinterpret_cast<device const char *>(v_cache);

    for (uint kp = k_start; kp < k_end; ++kp) {
        uint slot = (p.sliding > 0u) ? (kp % p.sliding) : kp;
        ulong koff = (ulong(slot) * p.nk + kh) * p.head_dim;
        float dot_qk = 0.0f;
        float vs_val = 1.0f;
        if (p.kv_int8 == 0u) {
            for (uint e = 0u; e < elems; ++e) {
                uint d = e * 32u + lane;
                if (d < p.head_dim) dot_qk += qv[e] * float(kh_base[koff + d]);
            }
        } else {
            float ks = float(k_scales[ulong(slot) * p.nk + kh]);
            vs_val = float(v_scales[ulong(slot) * p.nk + kh]);
            for (uint e = 0u; e < elems; ++e) {
                uint d = e * 32u + lane;
                if (d < p.head_dim) dot_qk += qv[e] * float(ki_base[koff + d]);
            }
            dot_qk *= ks;
        }
        float score = simd_sum(dot_qk);
        uint dist = qpos - kp;
        if (p.d_rel > 0u && dist < p.rel_extent) {
            float rb = (lane < p.d_rel) ? (rq_lane * rel_proj[ulong(lane) * p.rel_extent + dist]) : 0.0f;
            score += simd_sum(rb);
        }
        float m_new = max(m_val, score);
        float alpha = exp(m_val - m_new);
        float beta = exp(score - m_new);
        l_val = l_val * alpha + beta;
        float wv = beta * vs_val;
        if (p.kv_int8 == 0u) {
            for (uint e = 0u; e < elems; ++e) {
                uint d = e * 32u + lane;
                if (d < p.head_dim) acc[e] = acc[e] * alpha + wv * float(vh_base[koff + d]);
            }
        } else {
            for (uint e = 0u; e < elems; ++e) {
                uint d = e * 32u + lane;
                if (d < p.head_dim) acc[e] = acc[e] * alpha + wv * float(vi_base[koff + d]);
            }
        }
        m_val = m_new;
    }

    if (lane == 0u) part_ml[pidx] = float2(m_val, l_val);
    for (uint e = 0u; e < elems; ++e) {
        uint d = e * 32u + lane;
        if (d < p.head_dim) part_o[po_off + d] = acc[e];
    }
}

// Merge split-K FlashDecode partitions with optional attention sink and sigmoid gate.
kernel void ops_attn_split_reduce(device const float2 *part_ml [[buffer(0)]],
                                  device const float *part_o [[buffer(1)]],
                                  device const float *sinks [[buffer(2)]],
                                  device const float *gate [[buffer(3)]],
                                  device float *out [[buffer(4)]],
                                  constant OpsAttnParams &p [[buffer(5)]],
                                  uint2 tgid [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.nq || t >= p.count) return;
    ulong pbase = (ulong(t) * p.nq + h) * p.splits;
    float m_max = (p.has_sink != 0u) ? sinks[ulong(t) * p.nq + h] : -1e30f;
    for (uint s = 0u; s < p.splits; ++s) {
        float2 ml = part_ml[pbase + s];
        if (ml.y > 0.0f) m_max = max(m_max, ml.x);
    }
    float l_tot = (p.has_sink != 0u) ? exp(sinks[ulong(t) * p.nq + h] - m_max) : 0.0f;
    for (uint s = 0u; s < p.splits; ++s) {
        float2 ml = part_ml[pbase + s];
        if (ml.y > 0.0f) l_tot += ml.y * exp(ml.x - m_max);
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    ulong qoff = (ulong(t) * p.nq + h) * p.head_dim;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float acc = 0.0f;
        for (uint s = 0u; s < p.splits; ++s) {
            float2 ml = part_ml[pbase + s];
            if (ml.y > 0.0f) {
                acc += part_o[(pbase + s) * p.head_dim + d] * exp(ml.x - m_max);
            }
        }
        float v = acc * inv_l;
        if (p.has_gate != 0u) {
            float g = gate[qoff + d];
            v /= (1.0f + exp(-g));
        }
        out[qoff + d] = v;
    }
}

// ============================================================================
// Unified Bounded-SLRU Routed MoE Primitives (`ops_moe_*`)
// Supports Native NVFP4 (+ per-expert weight_scale_2), Native MXFP8, and
// 4-bit g64 Affine expert slabs resident in `ExpertCache`.
// ============================================================================

struct OpsRouteParams {
    uint count;
    uint n_experts;
    uint top_k;
    uint use_sigmoid; // 1 = sigmoid + bias selection, normalize selected; 0 = softmax
    uint has_bias;
    float route_scale;
};

// Sigmoid (or softmax) router top-K selection (supports up to 1024 experts, top_k <= 16).
kernel void ops_moe_route(device const float *logits [[buffer(0)]],
                          device const float *bias [[buffer(1)]],
                          device uint *top_ids [[buffer(2)]],
                          device float *top_wts [[buffer(3)]],
                          constant OpsRouteParams &p [[buffer(4)]],
                          uint t [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float scores[1024];
    threadgroup float biased[1024];
    if (t >= p.count || p.n_experts > 1024u) return;
    ulong lbase = ulong(t) * p.n_experts;

    if (p.use_sigmoid != 0u) {
        for (uint e = tid; e < p.n_experts; e += 256u) {
            float s = 1.0f / (1.0f + exp(-logits[lbase + e]));
            scores[e] = s;
            biased[e] = s + ((p.has_bias != 0u) ? bias[e] : 0.0f);
        }
    } else {
        // Softmax over experts (1 thread reduces max/sum for simplicity & exactness).
        for (uint e = tid; e < p.n_experts; e += 256u) {
            scores[e] = logits[lbase + e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float mx = scores[0];
            for (uint e = 1u; e < p.n_experts; ++e) mx = max(mx, scores[e]);
            float sum = 0.0f;
            for (uint e = 0u; e < p.n_experts; ++e) {
                float v = exp(scores[e] - mx);
                scores[e] = v;
                sum += v;
            }
            float inv = 1.0f / sum;
            for (uint e = 0u; e < p.n_experts; ++e) {
                scores[e] *= inv;
                biased[e] = scores[e] + ((p.has_bias != 0u) ? bias[e] : 0.0f);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        ulong obase = ulong(t) * p.top_k;
        float wsum = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            uint best_e = 0u;
            float best_b = -1e30f;
            for (uint e = 0u; e < p.n_experts; ++e) {
                float b = biased[e];
                if (b > best_b) {
                    best_b = b;
                    best_e = e;
                }
            }
            biased[best_e] = -1e30f;
            top_ids[obase + k] = best_e;
            float w = scores[best_e];
            top_wts[obase + k] = w;
            wsum += w;
        }
        float inv = p.route_scale / (wsum + 1e-20f);
        for (uint k = 0u; k < p.top_k; ++k) {
            top_wts[obase + k] *= inv;
        }
    }
}

struct OpsMoePlanePtr {
    uint64_t gate_addr;
    uint64_t up_addr;
    uint64_t down_addr;
    float gate_scale2;
    float up_scale2;
    float down_scale2;
    uint pad;
};

struct OpsMoeParams {
    uint count;         // number of tokens M
    uint top_k;         // active experts per token (e.g. 8)
    uint hidden;        // e.g. 2304 / 4608
    uint inter;         // e.g. 1152 / 2304
    uint fmt;           // 0 = NVFP4 (g16), 1 = MXFP8 (g32), 2 = Affine 4-bit (g64 BF16)
    uint act_mode;      // 0 = standard SwiGLU, 1 = SoftcappedSwiGLU(gate_cap, up_cap)
    float gate_cap;
    float up_cap;
    uint n_experts;     // total routed experts (used by ops_moe_build_buckets)
    uint fixed_buckets; // >0 = host-provided bucket count; 0 = read bucket_meta[0]
    uint tile_m;        // bucket tile size: 8 for SIMT, 32 for Metal 4.1 NAX
    uint pad_m;
};

inline float ops_moe_dot_row(uint64_t base_addr, uint row, uint cols, uint rows, uint fmt,
                             device const float *x, uint lane) {
    float acc = 0.0f;
    if (fmt == 0u) {
        // NVFP4: coalesced 64-bit uint2 loads (16 weights = 1 group per lane per step).
        device const uchar *w_base = reinterpret_cast<device const uchar *>(base_addr);
        ulong w_bytes = ulong(rows) * (cols >> 1);
        device const uint2 *w64 = reinterpret_cast<device const uint2 *>(w_base + ulong(row) * (cols >> 1));
        device const uchar *sc = w_base + w_bytes + ulong(row) * (cols >> 4);
        device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
        for (uint g = lane; g < (cols >> 4); g += 32u) {
            uint2 pk = w64[g];
            float s = float(kQuantFp8E4M3[sc[g]]);
            float4 w0 = float4(quant_decode_fp4_u16(ushort(pk.x & 0xFFFFu)));
            float4 w1 = float4(quant_decode_fp4_u16(ushort(pk.x >> 16)));
            float4 w2 = float4(quant_decode_fp4_u16(ushort(pk.y & 0xFFFFu)));
            float4 w3 = float4(quant_decode_fp4_u16(ushort(pk.y >> 16)));
            uint xoff = g * 4u;
            float d = dot(w0, x4[xoff + 0u]) + dot(w1, x4[xoff + 1u])
                    + dot(w2, x4[xoff + 2u]) + dot(w3, x4[xoff + 3u]);
            acc = fma(d, s, acc);
        }
    } else if (fmt == 1u) {
        // MXFP8: weights [rows, cols] uint8 E4M3, scales [rows, cols/32] uint8 UE8M0.
        device const uchar *w_base = reinterpret_cast<device const uchar *>(base_addr);
        ulong w_bytes = ulong(rows) * cols;
        device const uint2 *w64 = reinterpret_cast<device const uint2 *>(w_base + ulong(row) * cols);
        device const uchar *sc = w_base + w_bytes + ulong(row) * (cols >> 5);
        device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
        for (uint g = lane; g < (cols >> 5); g += 32u) {
            uint e = uint(sc[g]);
            float s = (e == 0u) ? 5.8774718e-39f : as_type<float>(e << 23);
            float d = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uint2 pk = w64[g * 4u + j];
                d += dot(float4(quant_decode_fp8_u32(pk.x)), x4[g * 8u + j * 2u + 0u])
                   + dot(float4(quant_decode_fp8_u32(pk.y)), x4[g * 8u + j * 2u + 1u]);
            }
            acc = fma(d, s, acc);
        }
    } else {
        // Affine 4-bit g64 BF16 scales + biases.
        device const uchar *w_base = reinterpret_cast<device const uchar *>(base_addr);
        ulong w_bytes = ulong(rows) * (cols >> 1);
        ulong s_bytes = ulong(rows) * (cols >> 6) * 2u;
        device const uint *w32 = reinterpret_cast<device const uint *>(w_base + ulong(row) * (cols >> 1));
        device const ushort *sc = reinterpret_cast<device const ushort *>(w_base + w_bytes) + ulong(row) * (cols >> 6);
        device const ushort *bi = reinterpret_cast<device const ushort *>(w_base + w_bytes + s_bytes) + ulong(row) * (cols >> 6);
        device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
        for (uint col = 0u; col < cols; col += 256u) {
            if (col + lane * 8u < cols) {
                uint wi = (col >> 3) + lane;
                uint gi = (col >> 6) + (lane >> 3);
                uint pw = w32[wi];
                float s = unpack_bf16_1(sc[gi]);
                float b = unpack_bf16_1(bi[gi]);
                float4 wa = float4(pw & 15u, (pw >> 4) & 15u, (pw >> 8) & 15u, (pw >> 12) & 15u) * s + b;
                float4 wb = float4((pw >> 16) & 15u, (pw >> 20) & 15u, (pw >> 24) & 15u, pw >> 28) * s + b;
                uint xo = (col >> 2) + lane * 2u;
                acc += dot(wa, x4[xo]) + dot(wb, x4[xo + 1u]);
            }
        }
    }
    return simd_sum(acc);
}

inline float ops_moe_act(float g, float u, uint act_mode, float gc, float uc) {
    if (act_mode == 1u) {
        float sg = 1.0f / (1.0f + exp(-g));
        return (tanh(g / gc) * gc * sg) * (tanh(u / uc) * uc);
    }
    return (g / (1.0f + exp(-g))) * u;
}

// Decode / small-M fused routed MoE gate+up+activation (single-pass x4 read + uint2 loads!).
// 4 SIMDs = 4 rows per TG, grid.x = inter/4, grid.y = count*top_k.
kernel void ops_moe_gate_up_act(device const float *x [[buffer(0)]],
                                device const uint *top_ids [[buffer(1)]],
                                device const OpsMoePlanePtr *planes [[buffer(2)]],
                                device float *mid [[buffer(3)]],
                                constant OpsMoeParams &p [[buffer(4)]],
                                uint2 tgid [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    uint row = tgid.x * 4u + sg;
    uint slot = tgid.y;
    if (row >= p.inter || slot >= p.count * p.top_k) return;
    uint t = slot / p.top_k;
    uint eid = top_ids[slot];
    OpsMoePlanePtr ep = planes[eid];
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x + ulong(t) * p.hidden);
    uint cols = p.hidden;
    float ag = 0.0f, au = 0.0f;

    if (p.fmt == 0u) {
        device const uchar *gb = reinterpret_cast<device const uchar *>(ep.gate_addr);
        device const uchar *ub = reinterpret_cast<device const uchar *>(ep.up_addr);
        ulong wb = ulong(p.inter) * (cols >> 1);
        device const uint2 *gw64 = reinterpret_cast<device const uint2 *>(gb + ulong(row) * (cols >> 1));
        device const uchar *gs = gb + wb + ulong(row) * (cols >> 4);
        device const uint2 *uw64 = reinterpret_cast<device const uint2 *>(ub + ulong(row) * (cols >> 1));
        device const uchar *us = ub + wb + ulong(row) * (cols >> 4);
        for (uint g = lane; g < (cols >> 4); g += 32u) {
            uint xoff = g * 4u;
            float4 a0 = x4[xoff + 0u], a1 = x4[xoff + 1u], a2 = x4[xoff + 2u], a3 = x4[xoff + 3u];
            uint2 gp = gw64[g];
            uint2 up = uw64[g];
            float gsc = float(kQuantFp8E4M3[gs[g]]);
            float usc = float(kQuantFp8E4M3[us[g]]);
            float dg = dot(float4(quant_decode_fp4_u16(ushort(gp.x & 0xFFFFu))), a0)
                     + dot(float4(quant_decode_fp4_u16(ushort(gp.x >> 16))),    a1)
                     + dot(float4(quant_decode_fp4_u16(ushort(gp.y & 0xFFFFu))), a2)
                     + dot(float4(quant_decode_fp4_u16(ushort(gp.y >> 16))),    a3);
            float du = dot(float4(quant_decode_fp4_u16(ushort(up.x & 0xFFFFu))), a0)
                     + dot(float4(quant_decode_fp4_u16(ushort(up.x >> 16))),    a1)
                     + dot(float4(quant_decode_fp4_u16(ushort(up.y & 0xFFFFu))), a2)
                     + dot(float4(quant_decode_fp4_u16(ushort(up.y >> 16))),    a3);
            ag = fma(dg, gsc, ag);
            au = fma(du, usc, au);
        }
    } else if (p.fmt == 1u) {
        device const uchar *gb = reinterpret_cast<device const uchar *>(ep.gate_addr);
        device const uchar *ub = reinterpret_cast<device const uchar *>(ep.up_addr);
        ulong wb = ulong(p.inter) * cols;
        device const uint2 *gw64 = reinterpret_cast<device const uint2 *>(gb + ulong(row) * cols);
        device const uchar *gs = gb + wb + ulong(row) * (cols >> 5);
        device const uint2 *uw64 = reinterpret_cast<device const uint2 *>(ub + ulong(row) * cols);
        device const uchar *us = ub + wb + ulong(row) * (cols >> 5);
        for (uint g = lane; g < (cols >> 5); g += 32u) {
            uint ge = uint(gs[g]), ue = uint(us[g]);
            float gsc = (ge == 0u) ? 5.8774718e-39f : as_type<float>(ge << 23);
            float usc = (ue == 0u) ? 5.8774718e-39f : as_type<float>(ue << 23);
            float dg = 0.0f, du = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                float4 xa = x4[g * 8u + j * 2u + 0u];
                float4 xb = x4[g * 8u + j * 2u + 1u];
                uint2 gp = gw64[g * 4u + j];
                uint2 up = uw64[g * 4u + j];
                dg += dot(float4(quant_decode_fp8_u32(gp.x)), xa) + dot(float4(quant_decode_fp8_u32(gp.y)), xb);
                du += dot(float4(quant_decode_fp8_u32(up.x)), xa) + dot(float4(quant_decode_fp8_u32(up.y)), xb);
            }
            ag = fma(dg, gsc, ag);
            au = fma(du, usc, au);
        }
    } else {
        device const float *xt = x + ulong(t) * p.hidden;
        ag = ops_moe_dot_row(ep.gate_addr, row, cols, p.inter, p.fmt, xt, lane);
        au = ops_moe_dot_row(ep.up_addr,   row, cols, p.inter, p.fmt, xt, lane);
        if (lane == 0u) {
            mid[ulong(slot) * p.inter + row] = ops_moe_act(ag * ep.gate_scale2, au * ep.up_scale2, p.act_mode, p.gate_cap, p.up_cap);
        }
        return;
    }
    float g = simd_sum(ag) * ep.gate_scale2;
    float u = simd_sum(au) * ep.up_scale2;
    if (lane == 0u) {
        mid[ulong(slot) * p.inter + row] = ops_moe_act(g, u, p.act_mode, p.gate_cap, p.up_cap);
    }
}

// High-occupancy decode routed MoE down_proj + weighted combine:
// 1 TG per (row, token) with `top_k` SIMDs running all active experts in parallel (8x concurrency!).
kernel void ops_moe_down_combine_par(device const float *mid [[buffer(0)]],
                                     device const uint *top_ids [[buffer(1)]],
                                     device const float *top_wts [[buffer(2)]],
                                     device const OpsMoePlanePtr *planes [[buffer(3)]],
                                     device float *out [[buffer(4)]],
                                     constant OpsMoeParams &p [[buffer(5)]],
                                     uint2 tgid [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[8];
    uint row = tgid.x;
    uint t = tgid.y;
    if (row >= p.hidden || t >= p.count || sg >= p.top_k) return;
    ulong slot = ulong(t) * p.top_k + sg;
    uint eid = top_ids[slot];
    float wt = top_wts[slot];
    OpsMoePlanePtr ep = planes[eid];
    device const float *mk = mid + slot * p.inter;
    float v = ops_moe_dot_row(ep.down_addr, row, p.inter, p.hidden, p.fmt, mk, lane);
    if (lane == 0u) partials[sg] = v * (wt * ep.down_scale2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < p.top_k) ? partials[lane] : 0.0f);
        if (lane == 0u) out[ulong(t) * p.hidden + row] = tot;
    }
}

// Fallback decode down_proj + combine for top_k > 8.
kernel void ops_moe_down_combine(device const float *mid [[buffer(0)]],
                                 device const uint *top_ids [[buffer(1)]],
                                 device const float *top_wts [[buffer(2)]],
                                 device const OpsMoePlanePtr *planes [[buffer(3)]],
                                 device float *out [[buffer(4)]],
                                 constant OpsMoeParams &p [[buffer(5)]],
                                 uint2 tgid [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
    uint row = tgid.x * 4u + sg;
    uint t = tgid.y;
    if (row >= p.hidden || t >= p.count) return;
    float tot = 0.0f;
    ulong sbase = ulong(t) * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint eid = top_ids[sbase + k];
        float wt = top_wts[sbase + k];
        OpsMoePlanePtr ep = planes[eid];
        device const float *mk = mid + (sbase + k) * p.inter;
        float v = ops_moe_dot_row(ep.down_addr, row, p.inter, p.hidden, p.fmt, mk, lane);
        tot += v * (wt * ep.down_scale2);
    }
    if (lane == 0u) {
        out[ulong(t) * p.hidden + row] = tot;
    }
}

// Grouped batched MoE bucket descriptor for fast prefill (reads each expert weight ONCE across up to 8 tokens/tile).
struct OpsMoeBucket {
    uint expert_id;
    uint start;
    uint len;
    uint pad;
};

// GPU bucket builder (1 TG x 256 threads, n_experts <= 512): enables single-CB resident prefill with ZERO CPU sync!
kernel void ops_moe_build_buckets(device const uint *top_ids [[buffer(0)]],
                                  device uint *sorted_slots [[buffer(1)]],
                                  device OpsMoeBucket *buckets [[buffer(2)]],
                                  device uint *bucket_meta [[buffer(3)]],
                                  constant OpsMoeParams &p [[buffer(4)]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint offsets[512];
    uint n_exp = min(p.n_experts, 512u);
    uint n_slots = p.count * p.top_k;
    for (uint e = tid; e < n_exp; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tid; s < n_slots; s += 256u) {
        uint eid = top_ids[s];
        if (eid < n_exp) {
            atomic_fetch_add_explicit(&counts[eid], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint cur = 0u;
        uint nb = 0u;
        uint tm = (p.tile_m > 0u) ? p.tile_m : 8u;
        for (uint e = 0u; e < n_exp; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            atomic_store_explicit(&offsets[e], cur, memory_order_relaxed);
            uint off = cur;
            uint rem = c;
            while (rem > 0u) {
                uint take = min(rem, tm);
                buckets[nb++] = OpsMoeBucket { e, off, take, 0u };
                off += take;
                rem -= take;
            }
            cur += c;
        }
        bucket_meta[0] = nb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tid; s < n_slots; s += 256u) {
        uint eid = top_ids[s];
        if (eid < n_exp) {
            uint dst = atomic_fetch_add_explicit(&offsets[eid], 1u, memory_order_relaxed);
            sorted_slots[dst] = s;
        }
    }
}

// Batched grouped MoE gate+up+act (zero stack spill: pure register accumulators + half4 decoded weights!).
kernel void ops_moe_grouped_gate_up(device const float *x [[buffer(0)]],
                                    device const uint *sorted_slots [[buffer(1)]],
                                    device const OpsMoeBucket *buckets [[buffer(2)]],
                                    device const OpsMoePlanePtr *planes [[buffer(3)]],
                                    device float *mid [[buffer(4)]],
                                    constant OpsMoeParams &p [[buffer(5)]],
                                    device const uint *bucket_meta [[buffer(6)]],
                                    uint2 tgid [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
    uint n_bkts = (p.fixed_buckets > 0u) ? p.fixed_buckets : bucket_meta[0];
    if (tgid.y >= n_bkts) return;
    uint row = tgid.x * 4u + sg;
    if (row >= p.inter) return;
    OpsMoeBucket bk = buckets[tgid.y];
    uint n = min(bk.len, 8u);
    if (n == 0u) return;
    OpsMoePlanePtr ep = planes[bk.expert_id];

    uint cols = p.hidden;
    uint cols4 = cols >> 2;
    uint s0 = sorted_slots[bk.start + 0u];
    uint s1 = (n > 1u) ? sorted_slots[bk.start + 1u] : s0;
    uint s2 = (n > 2u) ? sorted_slots[bk.start + 2u] : s0;
    uint s3 = (n > 3u) ? sorted_slots[bk.start + 3u] : s0;
    uint s4 = (n > 4u) ? sorted_slots[bk.start + 4u] : s0;
    uint s5 = (n > 5u) ? sorted_slots[bk.start + 5u] : s0;
    uint s6 = (n > 6u) ? sorted_slots[bk.start + 6u] : s0;
    uint s7 = (n > 7u) ? sorted_slots[bk.start + 7u] : s0;
    ulong b0 = ulong(s0 / p.top_k) * cols4;
    ulong b1 = ulong(s1 / p.top_k) * cols4;
    ulong b2 = ulong(s2 / p.top_k) * cols4;
    ulong b3 = ulong(s3 / p.top_k) * cols4;
    ulong b4 = ulong(s4 / p.top_k) * cols4;
    ulong b5 = ulong(s5 / p.top_k) * cols4;
    ulong b6 = ulong(s6 / p.top_k) * cols4;
    ulong b7 = ulong(s7 / p.top_k) * cols4;

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
    float au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);

    if (p.fmt == 0u) {
        device const uchar *gb = reinterpret_cast<device const uchar *>(ep.gate_addr);
        device const uchar *ub = reinterpret_cast<device const uchar *>(ep.up_addr);
        ulong wb = ulong(p.inter) * (cols >> 1);
        device const uint2 *gw64 = reinterpret_cast<device const uint2 *>(gb + ulong(row) * (cols >> 1));
        device const uchar *gs = gb + wb + ulong(row) * (cols >> 4);
        device const uint2 *uw64 = reinterpret_cast<device const uint2 *>(ub + ulong(row) * (cols >> 1));
        device const uchar *us = ub + wb + ulong(row) * (cols >> 4);
        for (uint g = lane; g < (cols >> 4); g += 32u) {
            uint2 gp = gw64[g];
            uint2 up = uw64[g];
            half gsc = kQuantFp8E4M3[gs[g]];
            half usc = kQuantFp8E4M3[us[g]];
            half4 gw0 = quant_decode_fp4_u16(ushort(gp.x & 0xFFFFu)) * gsc;
            half4 gw1 = quant_decode_fp4_u16(ushort(gp.x >> 16)) * gsc;
            half4 gw2 = quant_decode_fp4_u16(ushort(gp.y & 0xFFFFu)) * gsc;
            half4 gw3 = quant_decode_fp4_u16(ushort(gp.y >> 16)) * gsc;
            half4 uw0 = quant_decode_fp4_u16(ushort(up.x & 0xFFFFu)) * usc;
            half4 uw1 = quant_decode_fp4_u16(ushort(up.x >> 16)) * usc;
            half4 uw2 = quant_decode_fp4_u16(ushort(up.y & 0xFFFFu)) * usc;
            half4 uw3 = quant_decode_fp4_u16(ushort(up.y >> 16)) * usc;
            uint xo = g * 4u;
            #define GU_NVFP4_STEP(K, BASE) do { \
                float4 a0 = x4[(BASE) + xo + 0u], a1 = x4[(BASE) + xo + 1u]; \
                float4 a2 = x4[(BASE) + xo + 2u], a3 = x4[(BASE) + xo + 3u]; \
                ag##K += dot(float4(gw0), a0) + dot(float4(gw1), a1) + dot(float4(gw2), a2) + dot(float4(gw3), a3); \
                au##K += dot(float4(uw0), a0) + dot(float4(uw1), a1) + dot(float4(uw2), a2) + dot(float4(uw3), a3); \
            } while (0)
            GU_NVFP4_STEP(0, b0);
            if (n > 1u) { GU_NVFP4_STEP(1, b1); }
            if (n > 2u) { GU_NVFP4_STEP(2, b2); }
            if (n > 3u) { GU_NVFP4_STEP(3, b3); }
            if (n > 4u) { GU_NVFP4_STEP(4, b4); }
            if (n > 5u) { GU_NVFP4_STEP(5, b5); }
            if (n > 6u) { GU_NVFP4_STEP(6, b6); }
            if (n > 7u) { GU_NVFP4_STEP(7, b7); }
            #undef GU_NVFP4_STEP
        }
    } else if (p.fmt == 1u) {
        device const uchar *gb = reinterpret_cast<device const uchar *>(ep.gate_addr);
        device const uchar *ub = reinterpret_cast<device const uchar *>(ep.up_addr);
        ulong wb = ulong(p.inter) * cols;
        device const uint2 *gw64 = reinterpret_cast<device const uint2 *>(gb + ulong(row) * cols);
        device const uchar *gs = gb + wb + ulong(row) * (cols >> 5);
        device const uint2 *uw64 = reinterpret_cast<device const uint2 *>(ub + ulong(row) * cols);
        device const uchar *us = ub + wb + ulong(row) * (cols >> 5);
        for (uint g = lane; g < (cols >> 5); g += 32u) {
            uint ge = uint(gs[g]), ue = uint(us[g]);
            float gsc = (ge == 0u) ? 5.8774718e-39f : as_type<float>(ge << 23);
            float usc = (ue == 0u) ? 5.8774718e-39f : as_type<float>(ue << 23);
            for (uint j = 0u; j < 4u; ++j) {
                uint2 gp = gw64[g * 4u + j];
                uint2 up = uw64[g * 4u + j];
                float4 gw0 = float4(quant_decode_fp8_u32(gp.x)) * gsc;
                float4 gw1 = float4(quant_decode_fp8_u32(gp.y)) * gsc;
                float4 uw0 = float4(quant_decode_fp8_u32(up.x)) * usc;
                float4 uw1 = float4(quant_decode_fp8_u32(up.y)) * usc;
                uint xo = g * 8u + j * 2u;
                #define GU_MXFP8_STEP(K, BASE) do { \
                    float4 xa = x4[(BASE) + xo], xb4 = x4[(BASE) + xo + 1u]; \
                    ag##K += dot(gw0, xa) + dot(gw1, xb4); \
                    au##K += dot(uw0, xa) + dot(uw1, xb4); \
                } while (0)
                GU_MXFP8_STEP(0, b0);
                if (n > 1u) { GU_MXFP8_STEP(1, b1); }
                if (n > 2u) { GU_MXFP8_STEP(2, b2); }
                if (n > 3u) { GU_MXFP8_STEP(3, b3); }
                if (n > 4u) { GU_MXFP8_STEP(4, b4); }
                if (n > 5u) { GU_MXFP8_STEP(5, b5); }
                if (n > 6u) { GU_MXFP8_STEP(6, b6); }
                if (n > 7u) { GU_MXFP8_STEP(7, b7); }
                #undef GU_MXFP8_STEP
            }
        }
    } else {
        device const uchar *gb = reinterpret_cast<device const uchar *>(ep.gate_addr);
        device const uchar *ub = reinterpret_cast<device const uchar *>(ep.up_addr);
        ulong wb = ulong(p.inter) * (cols >> 1);
        ulong sb = ulong(p.inter) * (cols >> 6) * 2u;
        device const uint *gw = reinterpret_cast<device const uint *>(gb + ulong(row) * (cols >> 1));
        device const ushort *gs = reinterpret_cast<device const ushort *>(gb + wb) + ulong(row) * (cols >> 6);
        device const ushort *gbi = reinterpret_cast<device const ushort *>(gb + wb + sb) + ulong(row) * (cols >> 6);
        device const uint *uw = reinterpret_cast<device const uint *>(ub + ulong(row) * (cols >> 1));
        device const ushort *us = reinterpret_cast<device const ushort *>(ub + wb) + ulong(row) * (cols >> 6);
        device const ushort *ubi = reinterpret_cast<device const ushort *>(ub + wb + sb) + ulong(row) * (cols >> 6);
        for (uint col = 0u; col < cols; col += 256u) {
            if (col + lane * 8u < cols) {
                uint wi = (col >> 3) + lane;
                uint gi = (col >> 6) + (lane >> 3);
                uint gp = gw[wi], up = uw[wi];
                float gsc = unpack_bf16_1(gs[gi]), gbv = unpack_bf16_1(gbi[gi]);
                float usc = unpack_bf16_1(us[gi]), ubv = unpack_bf16_1(ubi[gi]);
                float4 gwa = float4(gp & 15u, (gp >> 4) & 15u, (gp >> 8) & 15u, (gp >> 12) & 15u) * gsc + gbv;
                float4 gwb = float4((gp >> 16) & 15u, (gp >> 20) & 15u, (gp >> 24) & 15u, gp >> 28) * gsc + gbv;
                float4 uwa = float4(up & 15u, (up >> 4) & 15u, (up >> 8) & 15u, (up >> 12) & 15u) * usc + ubv;
                float4 uwb = float4((up >> 16) & 15u, (up >> 20) & 15u, (up >> 24) & 15u, up >> 28) * usc + ubv;
                uint xo = (col >> 2) + lane * 2u;
                #define GU_AFF_STEP(K, BASE) do { \
                    float4 xa = x4[(BASE) + xo], xb4 = x4[(BASE) + xo + 1u]; \
                    ag##K += dot(gwa, xa) + dot(gwb, xb4); \
                    au##K += dot(uwa, xa) + dot(uwb, xb4); \
                } while (0)
                GU_AFF_STEP(0, b0);
                if (n > 1u) { GU_AFF_STEP(1, b1); }
                if (n > 2u) { GU_AFF_STEP(2, b2); }
                if (n > 3u) { GU_AFF_STEP(3, b3); }
                if (n > 4u) { GU_AFF_STEP(4, b4); }
                if (n > 5u) { GU_AFF_STEP(5, b5); }
                if (n > 6u) { GU_AFF_STEP(6, b6); }
                if (n > 7u) { GU_AFF_STEP(7, b7); }
                #undef GU_AFF_STEP
            }
        }
    }

    #define GU_STORE(K, SL) do { \
        float gv = simd_sum(ag##K) * ep.gate_scale2; \
        float uv = simd_sum(au##K) * ep.up_scale2; \
        if (lane == 0u) mid[ulong(SL) * p.inter + row] = ops_moe_act(gv, uv, p.act_mode, p.gate_cap, p.up_cap); \
    } while (0)
    GU_STORE(0, s0);
    if (n > 1u) { GU_STORE(1, s1); }
    if (n > 2u) { GU_STORE(2, s2); }
    if (n > 3u) { GU_STORE(3, s3); }
    if (n > 4u) { GU_STORE(4, s4); }
    if (n > 5u) { GU_STORE(5, s5); }
    if (n > 6u) { GU_STORE(6, s6); }
    if (n > 7u) { GU_STORE(7, s7); }
    #undef GU_STORE
}

// Batched grouped MoE down_proj (zero stack spill: pure register accumulators + half4 decoded weights!).
kernel void ops_moe_grouped_down(device const float *mid [[buffer(0)]],
                                 device const uint *sorted_slots [[buffer(1)]],
                                 device const float *top_wts [[buffer(2)]],
                                 device const OpsMoeBucket *buckets [[buffer(3)]],
                                 device const OpsMoePlanePtr *planes [[buffer(4)]],
                                 device float *slot_out [[buffer(5)]],
                                 constant OpsMoeParams &p [[buffer(6)]],
                                 device const uint *bucket_meta [[buffer(7)]],
                                 uint2 tgid [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
    uint n_bkts = (p.fixed_buckets > 0u) ? p.fixed_buckets : bucket_meta[0];
    if (tgid.y >= n_bkts) return;
    uint row = tgid.x * 4u + sg;
    if (row >= p.hidden) return;
    OpsMoeBucket bk = buckets[tgid.y];
    uint n = min(bk.len, 8u);
    if (n == 0u) return;
    OpsMoePlanePtr ep = planes[bk.expert_id];

    uint cols = p.inter;
    uint cols4 = cols >> 2;
    uint s0 = sorted_slots[bk.start + 0u];
    uint s1 = (n > 1u) ? sorted_slots[bk.start + 1u] : s0;
    uint s2 = (n > 2u) ? sorted_slots[bk.start + 2u] : s0;
    uint s3 = (n > 3u) ? sorted_slots[bk.start + 3u] : s0;
    uint s4 = (n > 4u) ? sorted_slots[bk.start + 4u] : s0;
    uint s5 = (n > 5u) ? sorted_slots[bk.start + 5u] : s0;
    uint s6 = (n > 6u) ? sorted_slots[bk.start + 6u] : s0;
    uint s7 = (n > 7u) ? sorted_slots[bk.start + 7u] : s0;
    ulong m0 = ulong(s0) * cols4;
    ulong m1 = ulong(s1) * cols4;
    ulong m2 = ulong(s2) * cols4;
    ulong m3 = ulong(s3) * cols4;
    ulong m4 = ulong(s4) * cols4;
    ulong m5 = ulong(s5) * cols4;
    ulong m6 = ulong(s6) * cols4;
    ulong m7 = ulong(s7) * cols4;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    device const float4 *m4p = reinterpret_cast<device const float4 *>(mid);

    if (p.fmt == 0u) {
        device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
        ulong wb = ulong(p.hidden) * (cols >> 1);
        device const uint2 *dw64 = reinterpret_cast<device const uint2 *>(db + ulong(row) * (cols >> 1));
        device const uchar *ds = db + wb + ulong(row) * (cols >> 4);
        for (uint g = lane; g < (cols >> 4); g += 32u) {
            uint2 dp = dw64[g];
            half dsc = kQuantFp8E4M3[ds[g]];
            half4 w0 = quant_decode_fp4_u16(ushort(dp.x & 0xFFFFu)) * dsc;
            half4 w1 = quant_decode_fp4_u16(ushort(dp.x >> 16)) * dsc;
            half4 w2 = quant_decode_fp4_u16(ushort(dp.y & 0xFFFFu)) * dsc;
            half4 w3 = quant_decode_fp4_u16(ushort(dp.y >> 16)) * dsc;
            uint mo = g * 4u;
            #define DN_NVFP4_STEP(K, BASE) do { \
                a##K += dot(float4(w0), m4p[(BASE) + mo + 0u]) + dot(float4(w1), m4p[(BASE) + mo + 1u]) \
                      + dot(float4(w2), m4p[(BASE) + mo + 2u]) + dot(float4(w3), m4p[(BASE) + mo + 3u]); \
            } while (0)
            DN_NVFP4_STEP(0, m0);
            if (n > 1u) { DN_NVFP4_STEP(1, m1); }
            if (n > 2u) { DN_NVFP4_STEP(2, m2); }
            if (n > 3u) { DN_NVFP4_STEP(3, m3); }
            if (n > 4u) { DN_NVFP4_STEP(4, m4); }
            if (n > 5u) { DN_NVFP4_STEP(5, m5); }
            if (n > 6u) { DN_NVFP4_STEP(6, m6); }
            if (n > 7u) { DN_NVFP4_STEP(7, m7); }
            #undef DN_NVFP4_STEP
        }
    } else if (p.fmt == 1u) {
        device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
        ulong wb = ulong(p.hidden) * cols;
        device const uint2 *dw64 = reinterpret_cast<device const uint2 *>(db + ulong(row) * cols);
        device const uchar *ds = db + wb + ulong(row) * (cols >> 5);
        for (uint g = lane; g < (cols >> 5); g += 32u) {
            uint de = uint(ds[g]);
            float dsc = (de == 0u) ? 5.8774718e-39f : as_type<float>(de << 23);
            for (uint j = 0u; j < 4u; ++j) {
                uint2 dp = dw64[g * 4u + j];
                float4 w0 = float4(quant_decode_fp8_u32(dp.x)) * dsc;
                float4 w1 = float4(quant_decode_fp8_u32(dp.y)) * dsc;
                uint mo = g * 8u + j * 2u;
                #define DN_MXFP8_STEP(K, BASE) do { \
                    a##K += dot(w0, m4p[(BASE) + mo]) + dot(w1, m4p[(BASE) + mo + 1u]); \
                } while (0)
                DN_MXFP8_STEP(0, m0);
                if (n > 1u) { DN_MXFP8_STEP(1, m1); }
                if (n > 2u) { DN_MXFP8_STEP(2, m2); }
                if (n > 3u) { DN_MXFP8_STEP(3, m3); }
                if (n > 4u) { DN_MXFP8_STEP(4, m4); }
                if (n > 5u) { DN_MXFP8_STEP(5, m5); }
                if (n > 6u) { DN_MXFP8_STEP(6, m6); }
                if (n > 7u) { DN_MXFP8_STEP(7, m7); }
                #undef DN_MXFP8_STEP
            }
        }
    } else {
        device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
        ulong wb = ulong(p.hidden) * (cols >> 1);
        ulong sb = ulong(p.hidden) * (cols >> 6) * 2u;
        device const uint *dw = reinterpret_cast<device const uint *>(db + ulong(row) * (cols >> 1));
        device const ushort *ds = reinterpret_cast<device const ushort *>(db + wb) + ulong(row) * (cols >> 6);
        device const ushort *dbi = reinterpret_cast<device const ushort *>(db + wb + sb) + ulong(row) * (cols >> 6);
        for (uint col = 0u; col < cols; col += 256u) {
            if (col + lane * 8u < cols) {
                uint wi = (col >> 3) + lane;
                uint gi = (col >> 6) + (lane >> 3);
                uint dp = dw[wi];
                float dsc = unpack_bf16_1(ds[gi]), dbv = unpack_bf16_1(dbi[gi]);
                float4 wa = float4(dp & 15u, (dp >> 4) & 15u, (dp >> 8) & 15u, (dp >> 12) & 15u) * dsc + dbv;
                float4 wb4 = float4((dp >> 16) & 15u, (dp >> 20) & 15u, (dp >> 24) & 15u, dp >> 28) * dsc + dbv;
                uint mo = (col >> 2) + lane * 2u;
                #define DN_AFF_STEP(K, BASE) do { \
                    a##K += dot(wa, m4p[(BASE) + mo]) + dot(wb4, m4p[(BASE) + mo + 1u]); \
                } while (0)
                DN_AFF_STEP(0, m0);
                if (n > 1u) { DN_AFF_STEP(1, m1); }
                if (n > 2u) { DN_AFF_STEP(2, m2); }
                if (n > 3u) { DN_AFF_STEP(3, m3); }
                if (n > 4u) { DN_AFF_STEP(4, m4); }
                if (n > 5u) { DN_AFF_STEP(5, m5); }
                if (n > 6u) { DN_AFF_STEP(6, m6); }
                if (n > 7u) { DN_AFF_STEP(7, m7); }
                #undef DN_AFF_STEP
            }
        }
    }

    #define DN_STORE(K, SL) do { \
        float v = simd_sum(a##K) * (top_wts[SL] * ep.down_scale2); \
        if (lane == 0u) slot_out[ulong(SL) * p.hidden + row] = v; \
    } while (0)
    DN_STORE(0, s0);
    if (n > 1u) { DN_STORE(1, s1); }
    if (n > 2u) { DN_STORE(2, s2); }
    if (n > 3u) { DN_STORE(3, s3); }
    if (n > 4u) { DN_STORE(4, s4); }
    if (n > 5u) { DN_STORE(5, s5); }
    if (n > 6u) { DN_STORE(6, s6); }
    if (n > 7u) { DN_STORE(7, s7); }
    #undef DN_STORE
}

// Sum top_k per-slot outputs into out[count, hidden].
kernel void ops_moe_slot_reduce(device const float *slot_out [[buffer(0)]],
                                device float *out [[buffer(1)]],
                                constant OpsMoeParams &p [[buffer(2)]],
                                uint2 gid [[thread_position_in_grid]]) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.hidden || t >= p.count) return;
    ulong sbase = ulong(t) * p.top_k;
    float sum = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        sum += slot_out[(sbase + k) * p.hidden + d];
    }
    out[ulong(t) * p.hidden + d] = sum;
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// ============================================================================
// Metal 4.1 Hardware NAX Grouped MoE Prefill (50 TFLOPS matmul2d, BM=32 BN=64 BK=64)
// Shared across NVFP4 (+ weight_scale_2), MXFP8, and Affine 4-bit g64 expert pools!
// ============================================================================

inline void ops_load_moe_w64x64(uint64_t base_addr, uint fmt, uint rows, uint cols,
                                uint n0, uint k0, threadgroup half *W_tg, uint tid) {
    uint r_base = tid >> 2; // 0..31
    uint chunk  = tid & 3u; // 0..3 (16 elems each)
    device const uchar *wb = reinterpret_cast<device const uchar *>(base_addr);
    if (fmt == 0u) {
        // NVFP4 g16: 1 chunk of 16 elems = 1 NVFP4 group (uint2 weights + 1 E4M3 scale byte)
        ulong w_bytes = ulong(rows) * (cols >> 1);
        uint g = (k0 >> 4) + chunk;
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint r_loc = r_base + pass * 32u;
            uint rg = min(n0 + r_loc, rows - 1u);
            device const uint2 *w64 = reinterpret_cast<device const uint2 *>(wb + ulong(rg) * (cols >> 1));
            half sc = kQuantFp8E4M3[wb[w_bytes + ulong(rg) * (cols >> 4) + g]];
            uint2 pk = w64[g];
            threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_loc * 64u + chunk * 16u);
            dst4[0] = quant_decode_fp4_u16(ushort(pk.x & 0xFFFFu)) * sc;
            dst4[1] = quant_decode_fp4_u16(ushort(pk.x >> 16)) * sc;
            dst4[2] = quant_decode_fp4_u16(ushort(pk.y & 0xFFFFu)) * sc;
            dst4[3] = quant_decode_fp4_u16(ushort(pk.y >> 16)) * sc;
        }
    } else if (fmt == 1u) {
        // MXFP8 g32: 1 chunk of 16 elems = half of one group (uint4 weights + 1 UE8M0 scale byte)
        ulong w_bytes = ulong(rows) * cols;
        uint g = (k0 >> 5) + (chunk >> 1);
        uint vec16 = (k0 + chunk * 16u) >> 4;
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint r_loc = r_base + pass * 32u;
            uint rg = min(n0 + r_loc, rows - 1u);
            device const uint4 *w128 = reinterpret_cast<device const uint4 *>(wb + ulong(rg) * cols);
            uint e = uint(wb[w_bytes + ulong(rg) * (cols >> 5) + g]);
            half sc = (e == 0u) ? half(0.0h) : half(as_type<float>(e << 23));
            uint4 pk = w128[vec16];
            threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_loc * 64u + chunk * 16u);
            dst4[0] = quant_decode_fp8_u32(pk.x) * sc;
            dst4[1] = quant_decode_fp8_u32(pk.y) * sc;
            dst4[2] = quant_decode_fp8_u32(pk.z) * sc;
            dst4[3] = quant_decode_fp8_u32(pk.w) * sc;
        }
    } else {
        // Affine 4-bit g64 BF16 scales + biases
        ulong w_bytes = ulong(rows) * (cols >> 1);
        ulong s_bytes = ulong(rows) * (cols >> 6) * 2u;
        uint g = k0 >> 6;
        uint col_u16 = (k0 + chunk * 16u) >> 2;
        device const ushort *sc_all = reinterpret_cast<device const ushort *>(wb + w_bytes);
        device const ushort *bi_all = reinterpret_cast<device const ushort *>(wb + w_bytes + s_bytes);
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint r_loc = r_base + pass * 32u;
            uint rg = min(n0 + r_loc, rows - 1u);
            device const ushort *wr = reinterpret_cast<device const ushort *>(wb + ulong(rg) * (cols >> 1));
            ulong sb_idx = ulong(rg) * (cols >> 6) + g;
            half sc = half(unpack_bf16_1(sc_all[sb_idx]));
            half bi = half(unpack_bf16_1(bi_all[sb_idx]));
            ushort4 pk = *reinterpret_cast<device const ushort4 *>(wr + col_u16);
            threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_loc * 64u + chunk * 16u);
            dst4[0] = half4(pk.x & 15u, (pk.x >> 4) & 15u, (pk.x >> 8) & 15u, (pk.x >> 12) & 15u) * sc + bi;
            dst4[1] = half4(pk.y & 15u, (pk.y >> 4) & 15u, (pk.y >> 8) & 15u, (pk.y >> 12) & 15u) * sc + bi;
            dst4[2] = half4(pk.z & 15u, (pk.z >> 4) & 15u, (pk.z >> 8) & 15u, (pk.z >> 12) & 15u) * sc + bi;
            dst4[3] = half4(pk.w & 15u, (pk.w >> 4) & 15u, (pk.w >> 8) & 15u, (pk.w >> 12) & 15u) * sc + bi;
        }
    }
}

kernel void ops_moe_grouped_gate_up_nax(device const float *x [[buffer(0)]],
                                        device const uint *sorted_slots [[buffer(1)]],
                                        device const OpsMoeBucket *buckets [[buffer(2)]],
                                        device const OpsMoePlanePtr *planes [[buffer(3)]],
                                        device float *mid [[buffer(4)]],
                                        constant OpsMoeParams &p [[buffer(5)]],
                                        device const uint *bucket_meta [[buffer(6)]],
                                        uint2 tgid [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    uint n_bkts = (p.fixed_buckets > 0u) ? p.fixed_buckets : bucket_meta[0];
    if (tgid.y >= n_bkts) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.inter) return;
    OpsMoeBucket bk = buckets[tgid.y];
    uint n = min(bk.len, 32u);
    if (n == 0u) return;
    OpsMoePlanePtr ep = planes[bk.expert_id];

    threadgroup uint tg_tok[32];
    threadgroup uint tg_slot[32];
    if (tid < n) {
        uint sl = sorted_slots[bk.start + tid];
        tg_slot[tid] = sl;
        tg_tok[tid] = sl / p.top_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 24 KB shared union: double-buffered A[2] (8KB) + W[2] (16KB) overlaps DRAM loads with NAX compute!
    threadgroup union {
        struct { half A[2][32 * 64]; half W[2][64 * 64]; } stg;
        struct { float Yg[32 * 64]; float Yu[32 * 64]; } ep;
    } sm;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 64, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA0 = tensor<threadgroup half, extents<int, 64, 32>, tensor_inline>(sm.stg.A[0], extents<int, 64, 32>());
    auto tA1 = tensor<threadgroup half, extents<int, 64, 32>, tensor_inline>(sm.stg.A[1], extents<int, 64, 32>());
    auto tW0 = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(sm.stg.W[0], extents<int, 64, 64>());
    auto tW1 = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(sm.stg.W[1], extents<int, 64, 64>());
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) acc_g[i] = 0.0f;
        if (acc_u.is_valid_element(i)) acc_u[i] = 0.0f;
    }

    uint m_loc = tid >> 2;
    uint chunk = tid & 3u;
    uint cols4 = p.hidden >> 2;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    bool m_valid = m_loc < n;
    ulong tok_base = m_valid ? (ulong(tg_tok[m_loc]) * cols4) : 0ul;
    uint a_off = m_loc * 64u + chunk * 16u;

    // Preload k0 = 0: A[0] + gate W[0]
    {
        threadgroup half4 *ad = reinterpret_cast<threadgroup half4 *>(sm.stg.A[0] + a_off);
        if (m_valid) {
            ulong xb = tok_base + ((chunk * 16u) >> 2);
            ad[0] = half4(x4[xb + 0u]); ad[1] = half4(x4[xb + 1u]);
            ad[2] = half4(x4[xb + 2u]); ad[3] = half4(x4[xb + 3u]);
        } else {
            ad[0] = half4(0.0h); ad[1] = half4(0.0h); ad[2] = half4(0.0h); ad[3] = half4(0.0h);
        }
        ops_load_moe_w64x64(ep.gate_addr, p.fmt, p.inter, p.hidden, n0, 0u, sm.stg.W[0], tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ab = 0u;
    for (uint k0 = 0u; k0 < p.hidden; k0 += 64u) {
        if (ab == 0u) op.run(tA0, tW0, acc_g);
        else          op.run(tA1, tW0, acc_g);
        // Load up W[1] (no hazard with W[0] or A[ab]!)
        ops_load_moe_w64x64(ep.up_addr, p.fmt, p.inter, p.hidden, n0, k0, sm.stg.W[1], tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ab == 0u) op.run(tA0, tW1, acc_u);
        else          op.run(tA1, tW1, acc_u);
        uint nk = k0 + 64u;
        if (nk < p.hidden) {
            uint nab = ab ^ 1u;
            threadgroup half4 *ad = reinterpret_cast<threadgroup half4 *>(sm.stg.A[nab] + a_off);
            if (m_valid) {
                ulong xb = tok_base + ((nk + chunk * 16u) >> 2);
                ad[0] = half4(x4[xb + 0u]); ad[1] = half4(x4[xb + 1u]);
                ad[2] = half4(x4[xb + 2u]); ad[3] = half4(x4[xb + 3u]);
            } else {
                ad[0] = half4(0.0h); ad[1] = half4(0.0h); ad[2] = half4(0.0h); ad[3] = half4(0.0h);
            }
            ops_load_moe_w64x64(ep.gate_addr, p.fmt, p.inter, p.hidden, n0, nk, sm.stg.W[0], tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ab = nab;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tYg = tensor<threadgroup float, extents<int, 64, 32>, tensor_inline>(sm.ep.Yg, extents<int, 64, 32>());
    auto tYu = tensor<threadgroup float, extents<int, 64, 32>, tensor_inline>(sm.ep.Yu, extents<int, 64, 32>());
    acc_g.store(tYg);
    acc_u.store(tYu);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads cooperatively apply SoftcappedSwiGLU / SwiGLU & write coalesced to `mid`.
    uint n_rem = min(64u, p.inter - n0);
    for (uint idx = tid; idx < n * 64u; idx += 128u) {
        uint m = idx >> 6;
        uint c = idx & 63u;
        if (c < n_rem) {
            float gv = sm.ep.Yg[idx] * ep.gate_scale2;
            float uv = sm.ep.Yu[idx] * ep.up_scale2;
            mid[ulong(tg_slot[m]) * p.inter + n0 + c] = ops_moe_act(gv, uv, p.act_mode, p.gate_cap, p.up_cap);
        }
    }
}

kernel void ops_moe_grouped_down_nax(device const float *mid [[buffer(0)]],
                                     device const uint *sorted_slots [[buffer(1)]],
                                     device const float *top_wts [[buffer(2)]],
                                     device const OpsMoeBucket *buckets [[buffer(3)]],
                                     device const OpsMoePlanePtr *planes [[buffer(4)]],
                                     device float *slot_out [[buffer(5)]],
                                     constant OpsMoeParams &p [[buffer(6)]],
                                     device const uint *bucket_meta [[buffer(7)]],
                                     uint2 tgid [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    uint n_bkts = (p.fixed_buckets > 0u) ? p.fixed_buckets : bucket_meta[0];
    if (tgid.y >= n_bkts) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.hidden) return;
    OpsMoeBucket bk = buckets[tgid.y];
    uint n = min(bk.len, 32u);
    if (n == 0u) return;
    OpsMoePlanePtr ep = planes[bk.expert_id];

    threadgroup uint tg_slot[32];
    threadgroup float tg_wt[32];
    if (tid < n) {
        uint sl = sorted_slots[bk.start + tid];
        tg_slot[tid] = sl;
        tg_wt[tid] = top_wts[sl] * ep.down_scale2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 24 KB shared union: double-buffered A[2] (8KB) + W[2] (16KB) -> 1 barrier per k0 step!
    threadgroup union {
        struct { half A[2][32 * 64]; half W[2][64 * 64]; } stg;
        float Y[32 * 64];
    } sm;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 64, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA0 = tensor<threadgroup half, extents<int, 64, 32>, tensor_inline>(sm.stg.A[0], extents<int, 64, 32>());
    auto tA1 = tensor<threadgroup half, extents<int, 64, 32>, tensor_inline>(sm.stg.A[1], extents<int, 64, 32>());
    auto tW0 = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(sm.stg.W[0], extents<int, 64, 64>());
    auto tW1 = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(sm.stg.W[1], extents<int, 64, 64>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    uint m_loc = tid >> 2;
    uint chunk = tid & 3u;
    uint cols4 = p.inter >> 2;
    device const float4 *m4 = reinterpret_cast<device const float4 *>(mid);
    bool m_valid = m_loc < n;
    ulong slot_base = m_valid ? (ulong(tg_slot[m_loc]) * cols4) : 0ul;
    uint a_off = m_loc * 64u + chunk * 16u;

    {
        threadgroup half4 *ad = reinterpret_cast<threadgroup half4 *>(sm.stg.A[0] + a_off);
        if (m_valid) {
            ulong mb = slot_base + ((chunk * 16u) >> 2);
            ad[0] = half4(m4[mb + 0u]); ad[1] = half4(m4[mb + 1u]);
            ad[2] = half4(m4[mb + 2u]); ad[3] = half4(m4[mb + 3u]);
        } else {
            ad[0] = half4(0.0h); ad[1] = half4(0.0h); ad[2] = half4(0.0h); ad[3] = half4(0.0h);
        }
        ops_load_moe_w64x64(ep.down_addr, p.fmt, p.hidden, p.inter, n0, 0u, sm.stg.W[0], tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.inter; k0 += 64u) {
        if (buf == 0u) op.run(tA0, tW0, acc);
        else           op.run(tA1, tW1, acc);
        uint nk = k0 + 64u;
        if (nk < p.inter) {
            uint nb = buf ^ 1u;
            threadgroup half4 *ad = reinterpret_cast<threadgroup half4 *>(sm.stg.A[nb] + a_off);
            if (m_valid) {
                ulong mb = slot_base + ((nk + chunk * 16u) >> 2);
                ad[0] = half4(m4[mb + 0u]); ad[1] = half4(m4[mb + 1u]);
                ad[2] = half4(m4[mb + 2u]); ad[3] = half4(m4[mb + 3u]);
            } else {
                ad[0] = half4(0.0h); ad[1] = half4(0.0h); ad[2] = half4(0.0h); ad[3] = half4(0.0h);
            }
            ops_load_moe_w64x64(ep.down_addr, p.fmt, p.hidden, p.inter, n0, nk, sm.stg.W[nb], tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf = nb;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tY = tensor<threadgroup float, extents<int, 64, 32>, tensor_inline>(sm.Y, extents<int, 64, 32>());
    acc.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_rem = min(64u, p.hidden - n0);
    for (uint idx = tid; idx < n * 64u; idx += 128u) {
        uint m = idx >> 6;
        uint c = idx & 63u;
        if (c < n_rem) {
            slot_out[ulong(tg_slot[m]) * p.hidden + n0 + c] = sm.Y[idx] * tg_wt[m];
        }
    }
}
#endif

struct OpsLogitParams {
    uint vocab;
    uint unpadded_vocab;
    float softcap;
};

// Apply optional logit softcapping (`tanh(x / cap) * cap`) and parallel greedy argmax over `0..unpadded_vocab`.
kernel void ops_logit_softcap_greedy(device float *logits [[buffer(0)]],
                                     device uint *win_ids [[buffer(1)]],
                                     device float *win_vals [[buffer(2)]],
                                     constant OpsLogitParams &p [[buffer(3)]],
                                     uint tgid [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm_v[8];
    threadgroup uint sm_i[8];
    uint start = tgid * 512u;
    float best_v = -1e30f;
    uint best_i = 0u;
    for (uint j = 0u; j < 2u; ++j) {
        uint idx = start + j * 256u + tid;
        if (idx < p.unpadded_vocab) {
            float v = logits[idx];
            if (p.softcap > 0.0f) {
                v = tanh(v / p.softcap) * p.softcap;
                logits[idx] = v;
            }
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
    }
    // SIMD reduction (exact lowest-index tie break)
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        sm_v[sg] = best_v;
        sm_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sm_v[lane] : -1e30f;
        uint id = (lane < 8u) ? sm_i[lane] : 0xFFFFFFFFu;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(v, off);
            uint oi = simd_shuffle_down(id, off);
            if (ov > v || (ov == v && oi < id)) {
                v = ov;
                id = oi;
            }
        }
        if (lane == 0u) {
            win_vals[tgid] = v;
            win_ids[tgid] = id;
        }
    }
}
