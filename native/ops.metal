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

// Byte-level device-to-device copy inside compute encoder (keeps Metal 4 inside single compute encoder).
kernel void ops_copy_u8(device const uchar *src [[buffer(0)]],
                        device uchar *dst [[buffer(1)]],
                        constant uint &n [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = src[gid];
}

struct OpsDenseParams {
    uint count;
    uint rows;
    uint cols;
    uint pad;
};

// High-occupancy K-split BF16 decode matvec for narrow-row / wide-K matrices
// (e.g. controller.down [64, 4608], router [128, 2304]): 4 SIMDs = 128 threads/row!
kernel void ops_dense_bf16_decode_k4(device const float *x [[buffer(0)]],
                                     device const ushort *w [[buffer(1)]],
                                     device float *y [[buffer(2)]],
                                     constant OpsDenseParams &p [[buffer(3)]],
                                     uint2 tgid [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm[4];
    uint row = tgid.x;
    uint t = tgid.y;
    if (row >= p.rows || t >= p.count) return;
    uint n4 = p.cols >> 2;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x + ulong(t) * p.cols);
    device const ushort4 *w4 = reinterpret_cast<device const ushort4 *>(w + ulong(row) * p.cols);
    float acc = 0.0f;
    for (uint j = tid; j < n4; j += 128u) {
        ushort4 bw = w4[j];
        float4 fw = float4(unpack_bf16_1(bw.x), unpack_bf16_1(bw.y),
                           unpack_bf16_1(bw.z), unpack_bf16_1(bw.w));
        acc += dot(fw, x4[j]);
    }
    acc = simd_sum(acc);
    if (lane == 0u) sm[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 4u ? sm[lane] : 0.0f);
        if (lane == 0u) y[ulong(t) * p.rows + row] = tot;
    }
}

struct OpsMultiAff4Params {
    uint count;
    uint cols;
    uint n_projs;
    uint total_tg_x;
    uint rows[6];
    uint tg_end[6];
    uint64_t w_addr[6];
    uint64_t s_addr[6];
    uint64_t b_addr[6];
    uint64_t y_addr[6];
};

// Fused multi-projection decode for up to 6 Affine 4-bit g64 matrices sharing ONE input `x`.
// Stages `x` ONCE into threadgroup half SRAM + exact FP32 group sums; 4 SIMDs x 2 rows = 8 rows/TG,
// 128-byte coalesced uint32 weight reads across 32 lanes (4 groups = 256 cols per SIMD iter).
kernel void ops_affine4_multi_decode(device const float *x [[buffer(0)]],
                                     constant OpsMultiAff4Params &p [[buffer(1)]],
                                     uint2 tgid [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half x_tg[4096];
    threadgroup float x_gsum[64];
    uint t = tgid.y;
    if (t >= p.count || tgid.x >= p.total_tg_x || p.cols > 4096u) return;

    // Identify which projection and local row block this TG owns.
    uint pidx = 0u;
    uint prev_tg = 0u;
    for (uint k = 0u; k < p.n_projs; ++k) {
        if (tgid.x < p.tg_end[k]) {
            pidx = k;
            break;
        }
        prev_tg = p.tg_end[k];
    }
    uint base_row = (tgid.x - prev_tg) * 8u;
    uint p_rows = p.rows[pidx];
    uint r0 = base_row + sg * 2u;
    uint r1 = r0 + 1u;
    bool v0 = r0 < p_rows;
    bool v1 = r1 < p_rows;

    // Cooperatively load x[t, 0..cols] into half SRAM and compute exact per-g64 FP32 sums.
    uint cols4 = p.cols >> 2;
    uint ng = p.cols >> 6;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x + ulong(t) * p.cols);
    threadgroup half4 *xh4 = reinterpret_cast<threadgroup half4 *>(x_tg);
    for (uint j = tid; j < cols4; j += 128u) {
        xh4[j] = half4(x4[j]);
    }
    for (uint g = sg; g < ng; g += 4u) {
        float gs = 0.0f;
        if (lane < 16u) {
            float4 v = x4[g * 16u + lane];
            gs = (v.x + v.y) + (v.z + v.w);
        }
        gs = simd_sum(gs);
        if (lane == 0u) x_gsum[g] = gs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!v0) return;

    uint words_per_row = p.cols >> 3;
    device const uint *w_base = reinterpret_cast<device const uint *>(p.w_addr[pidx]);
    device const ushort *s_base = reinterpret_cast<device const ushort *>(p.s_addr[pidx]);
    device const ushort *b_base = reinterpret_cast<device const ushort *>(p.b_addr[pidx]);
    device const uint *w0 = w_base + ulong(r0) * words_per_row;
    device const uint *w1 = v1 ? (w_base + ulong(r1) * words_per_row) : w0;
    device const ushort *s0 = s_base + ulong(r0) * ng;
    device const ushort *s1 = v1 ? (s_base + ulong(r1) * ng) : s0;
    device const ushort *b0 = b_base + ulong(r0) * ng;
    device const ushort *b1 = v1 ? (b_base + ulong(r1) * ng) : b0;

    float a0 = 0.0f, a1 = 0.0f;
    uint lane_in_g = lane & 7u;
    uint g_in_iter = lane >> 3;
    uint col = 0u;
    // 2x unrolled main loop (512 cols/iter = 4 concurrent 128-byte DRAM reads/SIMD for 2x MLP!).
    for (; col + 512u <= p.cols; col += 512u) {
        uint wi0 = (col >> 3) + lane;
        uint wi1 = wi0 + 32u;
        uint gi0 = (col >> 6) + g_in_iter;
        uint gi1 = gi0 + 4u;
        uint pw00 = w0[wi0], pw01 = w0[wi1];
        uint pw10 = v1 ? w1[wi0] : 0u;
        uint pw11 = v1 ? w1[wi1] : 0u;

        half4 xa0 = xh4[wi0 * 2u], xb0 = xh4[wi0 * 2u + 1u];
        half4 xa1 = xh4[wi1 * 2u], xb1 = xh4[wi1 * 2u + 1u];

        half4 n0a = half4(pw00 & 15u, (pw00 >> 4) & 15u, (pw00 >> 8) & 15u, (pw00 >> 12) & 15u);
        half4 n0b = half4((pw00 >> 16) & 15u, (pw00 >> 20) & 15u, (pw00 >> 24) & 15u, pw00 >> 28);
        a0 = fma(float(dot(n0a, xa0) + dot(n0b, xb0)), unpack_bf16_1(s0[gi0]), a0);
        if (lane_in_g == 0u) a0 = fma(x_gsum[gi0], unpack_bf16_1(b0[gi0]), a0);

        half4 n0c = half4(pw01 & 15u, (pw01 >> 4) & 15u, (pw01 >> 8) & 15u, (pw01 >> 12) & 15u);
        half4 n0d = half4((pw01 >> 16) & 15u, (pw01 >> 20) & 15u, (pw01 >> 24) & 15u, pw01 >> 28);
        a0 = fma(float(dot(n0c, xa1) + dot(n0d, xb1)), unpack_bf16_1(s0[gi1]), a0);
        if (lane_in_g == 0u) a0 = fma(x_gsum[gi1], unpack_bf16_1(b0[gi1]), a0);

        if (v1) {
            half4 n1a = half4(pw10 & 15u, (pw10 >> 4) & 15u, (pw10 >> 8) & 15u, (pw10 >> 12) & 15u);
            half4 n1b = half4((pw10 >> 16) & 15u, (pw10 >> 20) & 15u, (pw10 >> 24) & 15u, pw10 >> 28);
            a1 = fma(float(dot(n1a, xa0) + dot(n1b, xb0)), unpack_bf16_1(s1[gi0]), a1);
            if (lane_in_g == 0u) a1 = fma(x_gsum[gi0], unpack_bf16_1(b1[gi0]), a1);

            half4 n1c = half4(pw11 & 15u, (pw11 >> 4) & 15u, (pw11 >> 8) & 15u, (pw11 >> 12) & 15u);
            half4 n1d = half4((pw11 >> 16) & 15u, (pw11 >> 20) & 15u, (pw11 >> 24) & 15u, pw11 >> 28);
            a1 = fma(float(dot(n1c, xa1) + dot(n1d, xb1)), unpack_bf16_1(s1[gi1]), a1);
            if (lane_in_g == 0u) a1 = fma(x_gsum[gi1], unpack_bf16_1(b1[gi1]), a1);
        }
    }
    for (; col < p.cols; col += 256u) {
        uint wi = (col >> 3) + lane;
        if (wi < words_per_row) {
            uint gi = (col >> 6) + g_in_iter;
            half4 xa = xh4[wi * 2u];
            half4 xb = xh4[wi * 2u + 1u];

            uint pw0 = w0[wi];
            half4 n0a = half4(pw0 & 15u, (pw0 >> 4) & 15u, (pw0 >> 8) & 15u, (pw0 >> 12) & 15u);
            half4 n0b = half4((pw0 >> 16) & 15u, (pw0 >> 20) & 15u, (pw0 >> 24) & 15u, pw0 >> 28);
            float d0 = float(dot(n0a, xa) + dot(n0b, xb));
            a0 = fma(d0, unpack_bf16_1(s0[gi]), a0);
            if (lane_in_g == 0u) a0 = fma(x_gsum[gi], unpack_bf16_1(b0[gi]), a0);

            if (v1) {
                uint pw1 = w1[wi];
                half4 n1a = half4(pw1 & 15u, (pw1 >> 4) & 15u, (pw1 >> 8) & 15u, (pw1 >> 12) & 15u);
                half4 n1b = half4((pw1 >> 16) & 15u, (pw1 >> 20) & 15u, (pw1 >> 24) & 15u, pw1 >> 28);
                float d1 = float(dot(n1a, xa) + dot(n1b, xb));
                a1 = fma(d1, unpack_bf16_1(s1[gi]), a1);
                if (lane_in_g == 0u) a1 = fma(x_gsum[gi], unpack_bf16_1(b1[gi]), a1);
            }
        }
    }
    a0 = simd_sum(a0);
    if (v1) a1 = simd_sum(a1);
    if (lane == 0u) {
        device float *y_dst = reinterpret_cast<device float *>(p.y_addr[pidx]) + ulong(t) * p_rows;
        y_dst[r0] = a0;
        if (v1) y_dst[r1] = a1;
    }
}

struct OpsAff4GreedyParams {
    uint vocab;
    uint unpadded_vocab;
    uint cols;
    float softcap;
};

// Fused Affine 4-bit g64 LM Head + optional logit softcap + tile argmax (0 logit buffer writeback!).
// 8 SIMDs (256 threads) per TG handle 512 vocab rows (64 rows/SIMD in pairs of 2),
// reading `x` ONCE into half SRAM across all 512 rows -> saturates DRAM at 500+ GB/s!
kernel void ops_affine4_greedy_head(device const float *x [[buffer(0)]],
                                    device const uint *w_base [[buffer(1)]],
                                    device const ushort *s_base [[buffer(2)]],
                                    device const ushort *b_base [[buffer(3)]],
                                    device uint *win_ids [[buffer(4)]],
                                    device float *win_vals [[buffer(5)]],
                                    constant OpsAff4GreedyParams &p [[buffer(6)]],
                                    uint tgid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half x_tg[4096];
    threadgroup float x_gsum[64];
    threadgroup float sm_v[8];
    threadgroup uint sm_i[8];
    if (p.cols > 4096u) return;

    uint cols4 = p.cols >> 2;
    uint ng = p.cols >> 6;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    threadgroup half4 *xh4 = reinterpret_cast<threadgroup half4 *>(x_tg);
    for (uint j = tid; j < cols4; j += 256u) {
        xh4[j] = half4(x4[j]);
    }
    for (uint g = sg; g < ng; g += 8u) {
        float gs = 0.0f;
        if (lane < 16u) {
            float4 v = x4[g * 16u + lane];
            gs = (v.x + v.y) + (v.z + v.w);
        }
        gs = simd_sum(gs);
        if (lane == 0u) x_gsum[g] = gs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint words_per_row = p.cols >> 3;
    uint lane_in_g = lane & 7u;
    uint g_in_iter = lane >> 3;
    uint tile_start = tgid * 512u;
    float best_v = -1e30f;
    uint best_i = 0xFFFFFFFFu;

    for (uint pair = 0u; pair < 32u; ++pair) {
        uint r0 = tile_start + pair * 16u + sg * 2u;
        uint r1 = r0 + 1u;
        if (r0 >= p.unpadded_vocab) break;
        bool v1 = r1 < p.unpadded_vocab;
        device const uint *w0 = w_base + ulong(r0) * words_per_row;
        device const uint *w1 = v1 ? (w_base + ulong(r1) * words_per_row) : w0;
        device const ushort *s0 = s_base + ulong(r0) * ng;
        device const ushort *s1 = v1 ? (s_base + ulong(r1) * ng) : s0;
        device const ushort *b0 = b_base + ulong(r0) * ng;
        device const ushort *b1 = v1 ? (b_base + ulong(r1) * ng) : b0;

        float a0 = 0.0f, a1 = 0.0f;
        uint col = 0u;
        for (; col + 512u <= p.cols; col += 512u) {
            uint wi0 = (col >> 3) + lane;
            uint wi1 = wi0 + 32u;
            uint gi0 = (col >> 6) + g_in_iter;
            uint gi1 = gi0 + 4u;
            uint pw00 = w0[wi0], pw01 = w0[wi1];
            uint pw10 = v1 ? w1[wi0] : 0u;
            uint pw11 = v1 ? w1[wi1] : 0u;
            half4 xa0 = xh4[wi0 * 2u], xb0 = xh4[wi0 * 2u + 1u];
            half4 xa1 = xh4[wi1 * 2u], xb1 = xh4[wi1 * 2u + 1u];

            half4 n0a = half4(pw00 & 15u, (pw00 >> 4) & 15u, (pw00 >> 8) & 15u, (pw00 >> 12) & 15u);
            half4 n0b = half4((pw00 >> 16) & 15u, (pw00 >> 20) & 15u, (pw00 >> 24) & 15u, pw00 >> 28);
            a0 = fma(float(dot(n0a, xa0) + dot(n0b, xb0)), unpack_bf16_1(s0[gi0]), a0);
            if (lane_in_g == 0u) a0 = fma(x_gsum[gi0], unpack_bf16_1(b0[gi0]), a0);

            half4 n0c = half4(pw01 & 15u, (pw01 >> 4) & 15u, (pw01 >> 8) & 15u, (pw01 >> 12) & 15u);
            half4 n0d = half4((pw01 >> 16) & 15u, (pw01 >> 20) & 15u, (pw01 >> 24) & 15u, pw01 >> 28);
            a0 = fma(float(dot(n0c, xa1) + dot(n0d, xb1)), unpack_bf16_1(s0[gi1]), a0);
            if (lane_in_g == 0u) a0 = fma(x_gsum[gi1], unpack_bf16_1(b0[gi1]), a0);

            if (v1) {
                half4 n1a = half4(pw10 & 15u, (pw10 >> 4) & 15u, (pw10 >> 8) & 15u, (pw10 >> 12) & 15u);
                half4 n1b = half4((pw10 >> 16) & 15u, (pw10 >> 20) & 15u, (pw10 >> 24) & 15u, pw10 >> 28);
                a1 = fma(float(dot(n1a, xa0) + dot(n1b, xb0)), unpack_bf16_1(s1[gi0]), a1);
                if (lane_in_g == 0u) a1 = fma(x_gsum[gi0], unpack_bf16_1(b1[gi0]), a1);

                half4 n1c = half4(pw11 & 15u, (pw11 >> 4) & 15u, (pw11 >> 8) & 15u, (pw11 >> 12) & 15u);
                half4 n1d = half4((pw11 >> 16) & 15u, (pw11 >> 20) & 15u, (pw11 >> 24) & 15u, pw11 >> 28);
                a1 = fma(float(dot(n1c, xa1) + dot(n1d, xb1)), unpack_bf16_1(s1[gi1]), a1);
                if (lane_in_g == 0u) a1 = fma(x_gsum[gi1], unpack_bf16_1(b1[gi1]), a1);
            }
        }
        for (; col < p.cols; col += 256u) {
            uint wi = (col >> 3) + lane;
            if (wi < words_per_row) {
                uint gi = (col >> 6) + g_in_iter;
                half4 xa = xh4[wi * 2u];
                half4 xb = xh4[wi * 2u + 1u];

                uint pw0 = w0[wi];
                half4 n0a = half4(pw0 & 15u, (pw0 >> 4) & 15u, (pw0 >> 8) & 15u, (pw0 >> 12) & 15u);
                half4 n0b = half4((pw0 >> 16) & 15u, (pw0 >> 20) & 15u, (pw0 >> 24) & 15u, pw0 >> 28);
                a0 = fma(float(dot(n0a, xa) + dot(n0b, xb)), unpack_bf16_1(s0[gi]), a0);
                if (lane_in_g == 0u) a0 = fma(x_gsum[gi], unpack_bf16_1(b0[gi]), a0);

                if (v1) {
                    uint pw1 = w1[wi];
                    half4 n1a = half4(pw1 & 15u, (pw1 >> 4) & 15u, (pw1 >> 8) & 15u, (pw1 >> 12) & 15u);
                    half4 n1b = half4((pw1 >> 16) & 15u, (pw1 >> 20) & 15u, (pw1 >> 24) & 15u, pw1 >> 28);
                    a1 = fma(float(dot(n1a, xa) + dot(n1b, xb)), unpack_bf16_1(s1[gi]), a1);
                    if (lane_in_g == 0u) a1 = fma(x_gsum[gi], unpack_bf16_1(b1[gi]), a1);
                }
            }
        }
        a0 = simd_sum(a0);
        if (v1) a1 = simd_sum(a1);
        if (lane == 0u) {
            if (p.softcap > 0.0f) {
                a0 = tanh(a0 / p.softcap) * p.softcap;
                if (v1) a1 = tanh(a1 / p.softcap) * p.softcap;
            }
            if (a0 > best_v || (a0 == best_v && r0 < best_i)) { best_v = a0; best_i = r0; }
            if (v1 && (a1 > best_v || (a1 == best_v && r1 < best_i))) { best_v = a1; best_i = r1; }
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
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (lane == 0u) {
            win_vals[tgid] = v;
            win_ids[tgid] = id;
        }
    }
}

// Fast decode dense BF16 matvec for small K (cols <= 128, cols % 4 == 0, count <= 4):
// 4 SIMDs (128 threads) = 8 rows/TG (2 rows/SIMD, 16 contiguous lanes/row = 128-byte coalesced reads!),
// sharing cached input vector x in threadgroup memory -> 100% DRAM coalescing + full GPU occupancy.
kernel void ops_dense_bf16_smallk(device const float *x [[buffer(0)]],
                                  device const ushort *w [[buffer(1)]],
                                  device float *y [[buffer(2)]],
                                  constant OpsDenseParams &p [[buffer(3)]],
                                  uint2 tgid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float xs[128];
    uint t = tgid.y;
    if (t >= p.count) return;
    if (tid < p.cols) xs[tid] = x[ulong(t) * p.cols + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sub_sg = lane >> 4;
    uint sub_lane = lane & 15u;
    uint row = tgid.x * 8u + sg * 2u + sub_sg;
    float acc = 0.0f;
    if (row < p.rows) {
        device const ushort4 *w4 = reinterpret_cast<device const ushort4 *>(w + ulong(row) * p.cols);
        uint n4 = p.cols >> 2;
        for (uint j = sub_lane; j < n4; j += 16u) {
            ushort4 bw = w4[j];
            float4 fw = float4(unpack_bf16_1(bw.x), unpack_bf16_1(bw.y),
                               unpack_bf16_1(bw.z), unpack_bf16_1(bw.w));
            uint o = j * 4u;
            acc += dot(fw, float4(xs[o], xs[o + 1u], xs[o + 2u], xs[o + 3u]));
        }
    }
    acc += simd_shuffle_xor(acc, 8u);
    acc += simd_shuffle_xor(acc, 4u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 1u);
    if (sub_lane == 0u && row < p.rows) {
        y[ulong(t) * p.rows + row] = acc;
    }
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
// 4 SIMDs (128 threads) = 8 rows/TG (16 contiguous lanes/row = 128-byte coalesced cache lines!).
kernel void ops_message_gate_proj_apply(device const float *x [[buffer(0)]],
                                        device const float *msg [[buffer(1)]],
                                        device const float *hid [[buffer(2)]],
                                        device const ushort *forget_w [[buffer(3)]],
                                        device const ushort *gain_w [[buffer(4)]],
                                        device float *out [[buffer(5)]],
                                        constant OpsDenseParams &p [[buffer(6)]],
                                        uint2 tgid [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float zs[128];
    uint t = tgid.y;
    if (t >= p.count) return;
    if (tid < p.cols) zs[tid] = hid[ulong(t) * p.cols + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sub_sg = lane >> 4;
    uint sub_lane = lane & 15u;
    uint row = tgid.x * 8u + sg * 2u + sub_sg;
    float f = 0.0f, g = 0.0f;
    if (row < p.rows) {
        device const ushort4 *fw4 = reinterpret_cast<device const ushort4 *>(forget_w + ulong(row) * p.cols);
        device const ushort4 *gw4 = reinterpret_cast<device const ushort4 *>(gain_w + ulong(row) * p.cols);
        uint n4 = p.cols >> 2;
        for (uint j = sub_lane; j < n4; j += 16u) {
            uint o = j * 4u;
            float4 zv = float4(zs[o], zs[o + 1u], zs[o + 2u], zs[o + 3u]);
            ushort4 fb = fw4[j];
            ushort4 gb = gw4[j];
            f += dot(float4(unpack_bf16_1(fb.x), unpack_bf16_1(fb.y), unpack_bf16_1(fb.z), unpack_bf16_1(fb.w)), zv);
            g += dot(float4(unpack_bf16_1(gb.x), unpack_bf16_1(gb.y), unpack_bf16_1(gb.z), unpack_bf16_1(gb.w)), zv);
        }
    }
    f += simd_shuffle_xor(f, 8u); f += simd_shuffle_xor(f, 4u);
    f += simd_shuffle_xor(f, 2u); f += simd_shuffle_xor(f, 1u);
    g += simd_shuffle_xor(g, 8u); g += simd_shuffle_xor(g, 4u);
    g += simd_shuffle_xor(g, 2u); g += simd_shuffle_xor(g, 1u);
    if (sub_lane == 0u && row < p.rows) {
        ulong idx = ulong(t) * p.rows + row;
        out[idx] = (1.0f - tanh(f)) * x[idx] + tanh(g) * msg[idx];
    }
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
// Vectorized float4 path when dim % 4 == 0 for 4x wider DRAM/L2 loads.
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
    if ((p.dim & 3u) == 0u) {
        uint dim4 = p.dim >> 2;
        ulong base4 = ulong(tgid) * dim4;
        device const float4 *x4 = reinterpret_cast<device const float4 *>(x) + base4;
        device float4 *r4 = reinterpret_cast<device float4 *>(resid) + base4;
        device const float4 *g4 = reinterpret_cast<device const float4 *>(gamma);
        device float4 *o4 = reinterpret_cast<device float4 *>(out) + base4;
        float sum = 0.0f;
        for (uint i = tid; i < dim4; i += 256u) {
            float4 v = x4[i];
            if (p.has_resid != 0u) {
                v += r4[i];
                r4[i] = v;
            }
            sum += dot(v, v);
        }
        sum = simd_sum(sum);
        if (lane == 0u) sm[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float total = simd_sum(lane < 8u ? sm[lane] : 0.0f);
            if (lane == 0u) sm[0] = rsqrt(total / float(p.dim) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = sm[0];
        for (uint i = tid; i < dim4; i += 256u) {
            float4 v = (p.has_resid != 0u) ? r4[i] : x4[i];
            float4 g = (p.has_gamma != 0u) ? (g4[i] + float4(p.norm_offset)) : float4(1.0f);
            o4[i] = v * inv * g;
        }
        return;
    }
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

// 2D-parallel prefill ShortConvolution (count >= 16): all (c, t) execute concurrently (~25x faster!).
kernel void ops_short_conv_par(device const float *x [[buffer(0)]],
                               device const float *weight [[buffer(1)]],
                               device const float *state [[buffer(2)]],
                               device const float *resid [[buffer(3)]],
                               device float *out [[buffer(4)]],
                               constant OpsConvParams &p [[buffer(5)]],
                               uint2 gid [[thread_position_in_grid]]) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= p.channels || t >= p.count) return;
    ulong ch = ulong(p.channels);
    float w0 = weight[ulong(c) * 4u + 0u];
    float w1 = weight[ulong(c) * 4u + 1u];
    float w2 = weight[ulong(c) * 4u + 2u];
    float w3 = weight[ulong(c) * 4u + 3u];
    ulong off = ulong(t) * ch + c;
    float xt = x[off];
    float x1 = (t >= 1u) ? x[ulong(t - 1u) * ch + c] : state[2ul * ch + c];
    float x2 = (t >= 2u) ? x[ulong(t - 2u) * ch + c] : state[ulong(1u + t) * ch + c];
    float x3 = (t >= 3u) ? x[ulong(t - 3u) * ch + c] : state[ulong(t) * ch + c];
    float y = (w0 * x3 + w1 * x2 + w2 * x1 + w3 * xt + xt) * p.inv_scale;
    if (p.has_resid != 0u) y += resid[off];
    out[off] = y;
}

// Update rolling [3, channels] state after parallel prefill conv (requires p.count >= 3).
kernel void ops_short_conv_state(device const float *x [[buffer(0)]],
                                 device float *state [[buffer(1)]],
                                 constant OpsConvParams &p [[buffer(2)]],
                                 uint c [[thread_position_in_grid]]) {
    if (c >= p.channels) return;
    ulong ch = ulong(p.channels);
    state[0ul * ch + c] = x[ulong(p.count - 3u) * ch + c];
    state[1ul * ch + c] = x[ulong(p.count - 2u) * ch + c];
    state[2ul * ch + c] = x[ulong(p.count - 1u) * ch + c];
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

// 2D-parallel prefill Dynamic ShortConvolution (count >= 16).
kernel void ops_dyn_short_conv_par(device const float *x [[buffer(0)]],
                                   device const float *static_w [[buffer(1)]],
                                   device const float *dyn_w [[buffer(2)]],
                                   device const float *state [[buffer(3)]],
                                   device float *out [[buffer(4)]],
                                   constant OpsConvParams &p [[buffer(5)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= p.channels || t >= p.count) return;
    ulong ch = ulong(p.channels);
    uint hd = p.channels / p.n_heads;
    uint h = c / hd;
    float sw0 = static_w[0ul * ch + c];
    float sw1 = static_w[1ul * ch + c];
    float sw2 = static_w[2ul * ch + c];
    float sw3 = static_w[3ul * ch + c];
    ulong off = ulong(t) * ch + c;
    ulong doff = (ulong(t) * p.n_heads + h) * 4u;
    float xt = x[off];
    float x1 = (t >= 1u) ? x[ulong(t - 1u) * ch + c] : state[2ul * ch + c];
    float x2 = (t >= 2u) ? x[ulong(t - 2u) * ch + c] : state[ulong(1u + t) * ch + c];
    float x3 = (t >= 3u) ? x[ulong(t - 3u) * ch + c] : state[ulong(t) * ch + c];
    out[off] = (xt * (sw0 + dyn_w[doff + 0u])
              + x1 * (sw1 + dyn_w[doff + 1u])
              + x2 * (sw2 + dyn_w[doff + 2u])
              + x3 * (sw3 + dyn_w[doff + 3u])
              + xt) * p.inv_scale;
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
// Barrier-reduced single-pass RMS + multi-query dot product (3 TG barriers total regardless of S!).
kernel void ops_attn_residual(device const float *blocks [[buffer(0)]],
                              device const float *partial [[buffer(1)]],
                              device const float *queries [[buffer(2)]],
                              device float *out [[buffer(3)]],
                              constant OpsAttnResParams &p [[buffer(4)]],
                              uint t [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sm_sq[20][8];
    threadgroup float sm_d[4][20][8];
    threadgroup float inv_s[20];
    threadgroup float w_qs[4][20];
    if (t >= p.count) return;
    uint S = p.n_blocks + p.has_partial;
    if (S == 0u || S > 20u || p.n_queries > 4u) return;
    ulong block_stride = ulong(p.count) * p.dim;
    ulong tok_off = ulong(t) * p.dim;
    float scale = rsqrt(float(p.dim));
    bool use4 = ((p.dim & 3u) == 0u);
    uint dim4 = p.dim >> 2;

    // 1) Fused single-pass across all S blocks with ZERO barriers inside the loop!
    for (uint s = 0u; s < S; ++s) {
        device const float *src = (s < p.n_blocks)
            ? (blocks + ulong(s) * block_stride + tok_off)
            : (partial + tok_off);
        float sq = 0.0f;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        if (use4) {
            device const float4 *s4 = reinterpret_cast<device const float4 *>(src);
            device const float4 *q4 = reinterpret_cast<device const float4 *>(queries);
            for (uint d = tid; d < dim4; d += 256u) {
                float4 v = s4[d];
                if (p.pre_normalized == 0u) sq += dot(v, v);
                d0 += dot(q4[0u * dim4 + d], v);
                if (p.n_queries > 1u) d1 += dot(q4[1u * dim4 + d], v);
                if (p.n_queries > 2u) d2 += dot(q4[2u * dim4 + d], v);
                if (p.n_queries > 3u) d3 += dot(q4[3u * dim4 + d], v);
            }
        } else {
            for (uint d = tid; d < p.dim; d += 256u) {
                float v = src[d];
                if (p.pre_normalized == 0u) sq += v * v;
                d0 += queries[0u * p.dim + d] * v;
                if (p.n_queries > 1u) d1 += queries[1u * p.dim + d] * v;
                if (p.n_queries > 2u) d2 += queries[2u * p.dim + d] * v;
                if (p.n_queries > 3u) d3 += queries[3u * p.dim + d] * v;
            }
        }
        sq = simd_sum(sq);
        d0 = simd_sum(d0);
        if (p.n_queries > 1u) d1 = simd_sum(d1);
        if (p.n_queries > 2u) d2 = simd_sum(d2);
        if (p.n_queries > 3u) d3 = simd_sum(d3);
        if (lane == 0u) {
            sm_sq[s][sg] = sq;
            sm_d[0][s][sg] = d0;
            if (p.n_queries > 1u) sm_d[1][s][sg] = d1;
            if (p.n_queries > 2u) sm_d[2][s][sg] = d2;
            if (p.n_queries > 3u) sm_d[3][s][sg] = d3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel cross-SIMD reduction across all S blocks simultaneously (8 SIMDs work in parallel!)
    for (uint s = sg; s < S; s += 8u) {
        float tot_sq = (p.pre_normalized != 0u) ? 0.0f : simd_sum(lane < 8u ? sm_sq[s][lane] : 0.0f);
        float tot_d0 = simd_sum(lane < 8u ? sm_d[0][s][lane] : 0.0f);
        float tot_d1 = (p.n_queries > 1u) ? simd_sum(lane < 8u ? sm_d[1][s][lane] : 0.0f) : 0.0f;
        float tot_d2 = (p.n_queries > 2u) ? simd_sum(lane < 8u ? sm_d[2][s][lane] : 0.0f) : 0.0f;
        float tot_d3 = (p.n_queries > 3u) ? simd_sum(lane < 8u ? sm_d[3][s][lane] : 0.0f) : 0.0f;
        if (lane == 0u) {
            float inv = (p.pre_normalized != 0u) ? 1.0f : rsqrt(tot_sq / float(p.dim) + p.eps);
            inv_s[s] = inv;
            float sc = inv * scale;
            w_qs[0][s] = tot_d0 * sc;
            if (p.n_queries > 1u) w_qs[1][s] = tot_d1 * sc;
            if (p.n_queries > 2u) w_qs[2][s] = tot_d2 * sc;
            if (p.n_queries > 3u) w_qs[3][s] = tot_d3 * sc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2) Softmax over s in 0..S-1 for each query q (1 thread per query in parallel!).
    if (tid < p.n_queries) {
        uint q = tid;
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

    // 3) Single-pass weighted combination across all queries simultaneously (reads each block ONCE!).
    if (use4) {
        device float4 *o0 = reinterpret_cast<device float4 *>(out + 0u * block_stride + tok_off);
        device float4 *o1 = reinterpret_cast<device float4 *>(out + 1u * block_stride + tok_off);
        device float4 *o2 = reinterpret_cast<device float4 *>(out + 2u * block_stride + tok_off);
        device float4 *o3 = reinterpret_cast<device float4 *>(out + 3u * block_stride + tok_off);
        for (uint d = tid; d < dim4; d += 256u) {
            float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
            for (uint s = 0u; s < S; ++s) {
                device const float4 *s4 = reinterpret_cast<device const float4 *>(
                    (s < p.n_blocks) ? (blocks + ulong(s) * block_stride + tok_off) : (partial + tok_off));
                float4 v = s4[d];
                a0 += w_qs[0][s] * v;
                if (p.n_queries > 1u) a1 += w_qs[1][s] * v;
                if (p.n_queries > 2u) a2 += w_qs[2][s] * v;
                if (p.n_queries > 3u) a3 += w_qs[3][s] * v;
            }
            o0[d] = a0;
            if (p.n_queries > 1u) o1[d] = a1;
            if (p.n_queries > 2u) o2[d] = a2;
            if (p.n_queries > 3u) o3[d] = a3;
        }
    } else {
        for (uint d = tid; d < p.dim; d += 256u) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint s = 0u; s < S; ++s) {
                device const float *src = (s < p.n_blocks)
                    ? (blocks + ulong(s) * block_stride + tok_off)
                    : (partial + tok_off);
                float v = src[d];
                a0 += w_qs[0][s] * v;
                if (p.n_queries > 1u) a1 += w_qs[1][s] * v;
                if (p.n_queries > 2u) a2 += w_qs[2][s] * v;
                if (p.n_queries > 3u) a3 += w_qs[3][s] * v;
            }
            out[0u * block_stride + tok_off + d] = a0;
            if (p.n_queries > 1u) out[1u * block_stride + tok_off + d] = a1;
            if (p.n_queries > 2u) out[2u * block_stride + tok_off + d] = a2;
            if (p.n_queries > 3u) out[3u * block_stride + tok_off + d] = a3;
        }
    }
}

// Concatenate [rms_norm_unweighted(x), rms_norm_unweighted(msg)] -> pair[count, 2*dim] (float4 vectorized).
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
    if ((p.dim & 3u) == 0u) {
        uint dim4 = p.dim >> 2;
        device const float4 *x4 = reinterpret_cast<device const float4 *>(x) + ulong(t) * dim4;
        device const float4 *m4 = reinterpret_cast<device const float4 *>(msg) + ulong(t) * dim4;
        device float4 *p4 = reinterpret_cast<device float4 *>(pair) + ulong(t) * (2u * dim4);
        float sx = 0.0f, smv = 0.0f;
        for (uint d = tid; d < dim4; d += 256u) {
            float4 vx = x4[d];
            float4 vm = m4[d];
            sx += dot(vx, vx);
            smv += dot(vm, vm);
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
        for (uint d = tid; d < dim4; d += 256u) {
            p4[d] = x4[d] * ix;
            p4[dim4 + d] = m4[d] * im;
        }
        return;
    }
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
    uint kv_cap;       // allocated slots in KV buffer (sliding + chunk if sliding > 0 else max_ctx)
    uint sliding;      // 0 = full causal; >0 = sliding window ring size
    uint d_rel;        // 0 = no relative bias; e.g. 16 for Inkling-2
    uint rel_extent;   // e.g. 1024
    uint has_sink;     // 1 = per-query-head sink logit
    uint has_gate;     // 1 = fuse out * sigmoid(gate)
    uint kv_int8;      // 0 = FP16 KV; 1 = per-head symmetric INT8 KV + half scale
    float scale;       // rsqrt(head_dim)
    uint splits;       // split-K partitions for long-context decode
    float k_clip_thresh; // >0: fuse per-head K L2-norm clip directly in ops_kv_write (0 = off)
    float v_norm_eps;    // >0: fuse per-head unweighted V RMSNorm directly in ops_kv_write (0 = off)
};

// Write K and V for `count` tokens into FP16 or INT8 KV cache (linear or sliding ring),
// with optional fused K L2-norm clipping & unweighted V RMSNorm in registers (0 extra barriers!).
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
    uint slot = (p.sliding > 0u) ? (pos % p.kv_cap) : pos;
    if (slot >= p.kv_cap) return;
    ulong src_off = (ulong(t) * p.nk + kh) * p.head_dim;
    ulong dst_off = (ulong(slot) * p.nk + kh) * p.head_dim;

    if (p.head_dim <= 256u) {
        float kv[8] = {};
        float vv[8] = {};
        uint elems = (p.head_dim + 31u) / 32u;
        float ksq = 0.0f, vsq = 0.0f;
        for (uint e = 0u; e < elems; ++e) {
            uint d = e * 32u + lane;
            if (d < p.head_dim) {
                float fk = k_in[src_off + d];
                float fv = v_in[src_off + d];
                kv[e] = fk;
                vv[e] = fv;
                if (p.k_clip_thresh > 0.0f) ksq += fk * fk;
                if (p.v_norm_eps > 0.0f) vsq += fv * fv;
            }
        }
        float k_mult = 1.0f;
        if (p.k_clip_thresh > 0.0f) {
            float knorm = sqrt(simd_sum(ksq));
            k_mult = min(p.k_clip_thresh / (knorm + 1e-6f), 1.0f);
        }
        float v_mult = 1.0f;
        if (p.v_norm_eps > 0.0f) {
            v_mult = rsqrt(simd_sum(vsq) / float(p.head_dim) + p.v_norm_eps);
        }
        if (p.kv_int8 == 0u) {
            device half *kd = reinterpret_cast<device half *>(k_cache) + dst_off;
            device half *vd = reinterpret_cast<device half *>(v_cache) + dst_off;
            for (uint e = 0u; e < elems; ++e) {
                uint d = e * 32u + lane;
                if (d < p.head_dim) {
                    kd[d] = half(clamp(kv[e] * k_mult, -65504.0f, 65504.0f));
                    vd[d] = half(clamp(vv[e] * v_mult, -65504.0f, 65504.0f));
                }
            }
        } else {
            float kmax = 0.0f, vmax = 0.0f;
            for (uint e = 0u; e < elems; ++e) {
                uint d = e * 32u + lane;
                if (d < p.head_dim) {
                    kv[e] *= k_mult;
                    vv[e] *= v_mult;
                    kmax = max(kmax, fabs(kv[e]));
                    vmax = max(vmax, fabs(vv[e]));
                }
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
            for (uint e = 0u; e < elems; ++e) {
                uint d = e * 32u + lane;
                if (d < p.head_dim) {
                    kd[d] = char(rint(clamp(kv[e] * iks, -127.0f, 127.0f)));
                    vd[d] = char(rint(clamp(vv[e] * ivs, -127.0f, 127.0f)));
                }
            }
        }
        return;
    }

    float k_mult = 1.0f;
    if (p.k_clip_thresh > 0.0f) {
        float ksq = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) { float fk = k_in[src_off + d]; ksq += fk * fk; }
        k_mult = min(p.k_clip_thresh / (sqrt(simd_sum(ksq)) + 1e-6f), 1.0f);
    }
    float v_mult = 1.0f;
    if (p.v_norm_eps > 0.0f) {
        float vsq = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) { float fv = v_in[src_off + d]; vsq += fv * fv; }
        v_mult = rsqrt(simd_sum(vsq) / float(p.head_dim) + p.v_norm_eps);
    }
    if (p.kv_int8 == 0u) {
        device half *kd = reinterpret_cast<device half *>(k_cache) + dst_off;
        device half *vd = reinterpret_cast<device half *>(v_cache) + dst_off;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            kd[d] = half(clamp(k_in[src_off + d] * k_mult, -65504.0f, 65504.0f));
            vd[d] = half(clamp(v_in[src_off + d] * v_mult, -65504.0f, 65504.0f));
        }
    } else {
        float kmax = 0.0f, vmax = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            kmax = max(kmax, fabs(k_in[src_off + d] * k_mult));
            vmax = max(vmax, fabs(v_in[src_off + d] * v_mult));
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
            kd[d] = char(rint(clamp(k_in[src_off + d] * k_mult * iks, -127.0f, 127.0f)));
            vd[d] = char(rint(clamp(v_in[src_off + d] * v_mult * ivs, -127.0f, 127.0f)));
        }
    }
}

// Single-pass online FlashAttention (GQA-grouped when gqa <= 8 so sibling query heads share L1 KV!).
// Zero-spill pure-register float4 fast path for head_dim <= 128 (head_dim % 4 == 0); scalar fallback up to 256.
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
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    uint t = tgid.y;
    uint gqa = p.nq / p.nk;
    bool grouped = (gqa <= 8u && (p.nq % p.nk) == 0u);
    uint kh = grouped ? tgid.x : (tgid.x / gqa);
    uint h  = grouped ? (kh * gqa + sg) : tgid.x;
    if (h >= p.nq || kh >= p.nk || t >= p.count) return;
    uint qpos = p.base_pos + t;
    uint k_start = (p.sliding > 0u && qpos + 1u > p.sliding) ? (qpos + 1u - p.sliding) : 0u;
    uint k_end = qpos + 1u;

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

    if ((p.head_dim & 3u) == 0u && p.head_dim <= 128u) {
        uint hd4 = p.head_dim >> 2;
        device const float4 *q4 = reinterpret_cast<device const float4 *>(q_buf);
        ulong qoff4 = (ulong(t) * p.nq + h) * hd4;
        float4 qv = (lane < hd4) ? (q4[qoff4 + lane] * p.scale) : float4(0.0f);
        float4 acc = float4(0.0f);
        device const half4 *kh4 = reinterpret_cast<device const half4 *>(k_cache);
        device const half4 *vh4 = reinterpret_cast<device const half4 *>(v_cache);
        device const char4 *ki4 = reinterpret_cast<device const char4 *>(k_cache);
        device const char4 *vi4 = reinterpret_cast<device const char4 *>(v_cache);
        for (uint kp = k_start; kp < k_end; ++kp) {
            uint slot = (p.sliding > 0u) ? (kp % p.kv_cap) : kp;
            ulong koff4 = (ulong(slot) * p.nk + kh) * hd4;
            float dot_qk = 0.0f;
            float vs_val = 1.0f;
            if (p.kv_int8 == 0u) {
                if (lane < hd4) dot_qk = dot(qv, float4(kh4[koff4 + lane]));
            } else {
                float ks = float(k_scales[ulong(slot) * p.nk + kh]);
                vs_val = float(v_scales[ulong(slot) * p.nk + kh]);
                if (lane < hd4) dot_qk = dot(qv, float4(ki4[koff4 + lane])) * ks;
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
            if (lane < hd4) {
                float4 vv = (p.kv_int8 == 0u) ? float4(vh4[koff4 + lane]) : float4(vi4[koff4 + lane]);
                acc = acc * alpha + vv * wv;
            }
            m_val = m_new;
        }
        if (lane < hd4) {
            float4 res = acc * ((l_val > 0.0f) ? (1.0f / l_val) : 0.0f);
            if (p.has_gate != 0u) {
                device const float4 *gate4 = reinterpret_cast<device const float4 *>(gate);
                res /= (float4(1.0f) + exp(-gate4[qoff4 + lane]));
            }
            reinterpret_cast<device float4 *>(out)[qoff4 + lane] = res;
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

    device const half *kh_base = reinterpret_cast<device const half *>(k_cache);
    device const half *vh_base = reinterpret_cast<device const half *>(v_cache);
    device const char *ki_base = reinterpret_cast<device const char *>(k_cache);
    device const char *vi_base = reinterpret_cast<device const char *>(v_cache);

    for (uint kp = k_start; kp < k_end; ++kp) {
        uint slot = (p.sliding > 0u) ? (kp % p.kv_cap) : kp;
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
            uint slot = (p.sliding > 0u) ? (kp % p.kv_cap) : kp;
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
// GQA-grouped when gqa <= 8: all `gqa` query heads sharing KV head `kh` co-reside in
// one TG on the same GPU core (3x-8x less L2/DRAM KV traffic!) with vectorized half4/char4 loads.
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
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    uint s = tgid.x;
    uint t = tgid.z;
    uint gqa = p.nq / p.nk;
    bool grouped = (gqa <= 8u && (p.nq % p.nk) == 0u);
    uint kh = grouped ? tgid.y : (tgid.y / gqa);
    uint h  = grouped ? (kh * gqa + sg) : tgid.y;
    if (s >= p.splits || h >= p.nq || kh >= p.nk || t >= p.count) return;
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

    if ((p.head_dim & 3u) == 0u && p.head_dim <= 128u) {
        uint hd4 = p.head_dim >> 2;
        device const float4 *q4 = reinterpret_cast<device const float4 *>(q_buf);
        ulong qoff4 = (ulong(t) * p.nq + h) * hd4;
        float4 qv = (lane < hd4) ? (q4[qoff4 + lane] * p.scale) : float4(0.0f);
        float4 acc = float4(0.0f);
        float m_val = -1e30f;
        float l_val = 0.0f;
        device const half4 *kh4 = reinterpret_cast<device const half4 *>(k_cache);
        device const half4 *vh4 = reinterpret_cast<device const half4 *>(v_cache);
        device const char4 *ki4 = reinterpret_cast<device const char4 *>(k_cache);
        device const char4 *vi4 = reinterpret_cast<device const char4 *>(v_cache);
        for (uint kp = k_start; kp < k_end; ++kp) {
            uint slot = (p.sliding > 0u) ? (kp % p.kv_cap) : kp;
            ulong koff4 = (ulong(slot) * p.nk + kh) * hd4;
            float dot_qk = 0.0f;
            float vs_val = 1.0f;
            if (p.kv_int8 == 0u) {
                if (lane < hd4) dot_qk = dot(qv, float4(kh4[koff4 + lane]));
            } else {
                float ks = float(k_scales[ulong(slot) * p.nk + kh]);
                vs_val = float(v_scales[ulong(slot) * p.nk + kh]);
                if (lane < hd4) dot_qk = dot(qv, float4(ki4[koff4 + lane])) * ks;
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
            if (lane < hd4) {
                float4 vv = (p.kv_int8 == 0u) ? float4(vh4[koff4 + lane]) : float4(vi4[koff4 + lane]);
                acc = acc * alpha + vv * wv;
            }
            m_val = m_new;
        }
        if (lane == 0u) part_ml[pidx] = float2(m_val, l_val);
        if (lane < hd4) reinterpret_cast<device float4 *>(part_o)[pidx * hd4 + lane] = acc;
        return;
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
            uint slot = (p.sliding > 0u) ? (kp % p.kv_cap) : kp;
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
        uint slot = (p.sliding > 0u) ? (kp % p.kv_cap) : kp;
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
// Uses parallel 8-SIMD reduction for top-K selection (~10x faster than single-thread scan!).
kernel void ops_moe_route(device const float *logits [[buffer(0)]],
                          device const float *bias [[buffer(1)]],
                          device uint *top_ids [[buffer(2)]],
                          device float *top_wts [[buffer(3)]],
                          constant OpsRouteParams &p [[buffer(4)]],
                          uint t [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scores[1024];
    threadgroup float biased[1024];
    threadgroup float sm_v[8];
    threadgroup uint sm_i[8];
    threadgroup float sel_w[16];
    if (t >= p.count || p.n_experts > 1024u) return;
    ulong lbase = ulong(t) * p.n_experts;

    if (p.use_sigmoid != 0u) {
        for (uint e = tid; e < p.n_experts; e += 256u) {
            float s = 1.0f / (1.0f + exp(-logits[lbase + e]));
            scores[e] = s;
            biased[e] = s + ((p.has_bias != 0u) ? bias[e] : 0.0f);
        }
    } else {
        float lmax = -1e30f;
        for (uint e = tid; e < p.n_experts; e += 256u) {
            float v = logits[lbase + e];
            scores[e] = v;
            lmax = max(lmax, v);
        }
        lmax = simd_max(lmax);
        if (lane == 0u) sm_v[sg] = lmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float mx = simd_max(lane < 8u ? sm_v[lane] : -1e30f);
            if (lane == 0u) sm_v[0] = mx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mx = sm_v[0];
        float lsum = 0.0f;
        for (uint e = tid; e < p.n_experts; e += 256u) {
            float ex = exp(scores[e] - mx);
            scores[e] = ex;
            lsum += ex;
        }
        lsum = simd_sum(lsum);
        if (lane == 0u) sm_v[sg] = lsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 8u ? sm_v[lane] : 0.0f);
            if (lane == 0u) sm_v[0] = 1.0f / tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = sm_v[0];
        for (uint e = tid; e < p.n_experts; e += 256u) {
            float s = scores[e] * inv;
            scores[e] = s;
            biased[e] = s + ((p.has_bias != 0u) ? bias[e] : 0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong obase = ulong(t) * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        float bv = -1e30f;
        uint bi = 0xFFFFFFFFu;
        for (uint e = tid; e < p.n_experts; e += 256u) {
            float v = biased[e];
            if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
        }
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(bv, off);
            uint oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { sm_v[sg] = bv; sm_i[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float v = (lane < 8u) ? sm_v[lane] : -1e30f;
            uint id = (lane < 8u) ? sm_i[lane] : 0xFFFFFFFFu;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(v, off);
                uint oi = simd_shuffle_down(id, off);
                if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
            }
            if (lane == 0u) {
                uint best_e = (id < p.n_experts) ? id : 0u;
                biased[best_e] = -1e30f;
                top_ids[obase + k] = best_e;
                sel_w[k] = scores[best_e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float wsum = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) wsum += sel_w[k];
        float inv = p.route_scale / (wsum + 1e-20f);
        for (uint k = 0u; k < p.top_k; ++k) top_wts[obase + k] = sel_w[k] * inv;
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

// High-BW decode fused routed MoE gate+up+activation (2 rows/SIMD = 8 rows/TG,
// stages x ONCE into threadgroup half SRAM, native half4 dots + FP32 scale accum,
// writes compact FP16 `mid` for 2x smaller L1-resident down_proj input!).
// Grid: ((inter + 7) / 8, count * top_k, 1), TG = 128 (4 SIMDs).
kernel void ops_moe_gate_up_act(device const float *x [[buffer(0)]],
                                device const uint *top_ids [[buffer(1)]],
                                device const OpsMoePlanePtr *planes [[buffer(2)]],
                                device half *mid [[buffer(3)]],
                                constant OpsMoeParams &p [[buffer(4)]],
                                uint2 tgid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half x_tg[4096];
    threadgroup float x_gsum[64];
    uint slot = tgid.y;
    if (slot >= p.count * p.top_k) return;
    uint t = slot / p.top_k;
    uint cols = p.hidden;
    bool use_tg = (cols <= 4096u && (cols & 3u) == 0u);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x + ulong(t) * cols);
    threadgroup half4 *xh4 = reinterpret_cast<threadgroup half4 *>(x_tg);
    if (use_tg) {
        uint cols4 = cols >> 2;
        for (uint j = tid; j < cols4; j += 128u) {
            xh4[j] = half4(x4[j]);
        }
        if (p.fmt == 2u && (cols & 63u) == 0u) {
            uint ng = cols >> 6;
            for (uint g = sg; g < ng; g += 4u) {
                float gs = 0.0f;
                if (lane < 16u) {
                    float4 v = x4[g * 16u + lane];
                    gs = (v.x + v.y) + (v.z + v.w);
                }
                gs = simd_sum(gs);
                if (lane == 0u) x_gsum[g] = gs;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint r0 = tgid.x * 8u + sg * 2u;
    uint r1 = r0 + 1u;
    if (r0 >= p.inter) return;
    bool v1 = r1 < p.inter;
    uint eid = top_ids[slot];
    OpsMoePlanePtr ep = planes[eid];
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;

    if (p.fmt == 0u) {
        device const uchar *gb = reinterpret_cast<device const uchar *>(ep.gate_addr);
        device const uchar *ub = reinterpret_cast<device const uchar *>(ep.up_addr);
        ulong wb = ulong(p.inter) * (cols >> 1);
        uint r_stride = cols >> 1;
        uint s_stride = cols >> 4;
        device const uint2 *gw0 = reinterpret_cast<device const uint2 *>(gb + ulong(r0) * r_stride);
        device const uint2 *gw1 = v1 ? reinterpret_cast<device const uint2 *>(gb + ulong(r1) * r_stride) : gw0;
        device const uchar *gs0 = gb + wb + ulong(r0) * s_stride;
        device const uchar *gs1 = v1 ? (gb + wb + ulong(r1) * s_stride) : gs0;
        device const uint2 *uw0 = reinterpret_cast<device const uint2 *>(ub + ulong(r0) * r_stride);
        device const uint2 *uw1 = v1 ? reinterpret_cast<device const uint2 *>(ub + ulong(r1) * r_stride) : uw0;
        device const uchar *us0 = ub + wb + ulong(r0) * s_stride;
        device const uchar *us1 = v1 ? (ub + wb + ulong(r1) * s_stride) : us0;
        for (uint g = lane; g < s_stride; g += 32u) {
            uint xo = g * 4u;
            half4 a0 = use_tg ? xh4[xo + 0u] : half4(x4[xo + 0u]);
            half4 a1 = use_tg ? xh4[xo + 1u] : half4(x4[xo + 1u]);
            half4 a2 = use_tg ? xh4[xo + 2u] : half4(x4[xo + 2u]);
            half4 a3 = use_tg ? xh4[xo + 3u] : half4(x4[xo + 3u]);

            uint2 gp0 = gw0[g];
            uint2 up0 = uw0[g];
            float gsc0 = float(kQuantFp8E4M3[gs0[g]]);
            float usc0 = float(kQuantFp8E4M3[us0[g]]);
            half dg0 = dot(quant_decode_fp4_u16(ushort(gp0.x & 0xFFFFu)), a0)
                     + dot(quant_decode_fp4_u16(ushort(gp0.x >> 16)),    a1)
                     + dot(quant_decode_fp4_u16(ushort(gp0.y & 0xFFFFu)), a2)
                     + dot(quant_decode_fp4_u16(ushort(gp0.y >> 16)),    a3);
            half du0 = dot(quant_decode_fp4_u16(ushort(up0.x & 0xFFFFu)), a0)
                     + dot(quant_decode_fp4_u16(ushort(up0.x >> 16)),    a1)
                     + dot(quant_decode_fp4_u16(ushort(up0.y & 0xFFFFu)), a2)
                     + dot(quant_decode_fp4_u16(ushort(up0.y >> 16)),    a3);
            ag0 = fma(float(dg0), gsc0, ag0);
            au0 = fma(float(du0), usc0, au0);

            if (v1) {
                uint2 gp1 = gw1[g];
                uint2 up1 = uw1[g];
                float gsc1 = float(kQuantFp8E4M3[gs1[g]]);
                float usc1 = float(kQuantFp8E4M3[us1[g]]);
                half dg1 = dot(quant_decode_fp4_u16(ushort(gp1.x & 0xFFFFu)), a0)
                         + dot(quant_decode_fp4_u16(ushort(gp1.x >> 16)),    a1)
                         + dot(quant_decode_fp4_u16(ushort(gp1.y & 0xFFFFu)), a2)
                         + dot(quant_decode_fp4_u16(ushort(gp1.y >> 16)),    a3);
                half du1 = dot(quant_decode_fp4_u16(ushort(up1.x & 0xFFFFu)), a0)
                         + dot(quant_decode_fp4_u16(ushort(up1.x >> 16)),    a1)
                         + dot(quant_decode_fp4_u16(ushort(up1.y & 0xFFFFu)), a2)
                         + dot(quant_decode_fp4_u16(ushort(up1.y >> 16)),    a3);
                ag1 = fma(float(dg1), gsc1, ag1);
                au1 = fma(float(du1), usc1, au1);
            }
        }
    } else if (p.fmt == 1u) {
        device const uchar *gb = reinterpret_cast<device const uchar *>(ep.gate_addr);
        device const uchar *ub = reinterpret_cast<device const uchar *>(ep.up_addr);
        ulong wb = ulong(p.inter) * cols;
        uint s_stride = cols >> 5;
        device const uint4 *gw0 = reinterpret_cast<device const uint4 *>(gb + ulong(r0) * cols);
        device const uint4 *gw1 = v1 ? reinterpret_cast<device const uint4 *>(gb + ulong(r1) * cols) : gw0;
        device const uchar *gs0 = gb + wb + ulong(r0) * s_stride;
        device const uchar *gs1 = v1 ? (gb + wb + ulong(r1) * s_stride) : gs0;
        device const uint4 *uw0 = reinterpret_cast<device const uint4 *>(ub + ulong(r0) * cols);
        device const uint4 *uw1 = v1 ? reinterpret_cast<device const uint4 *>(ub + ulong(r1) * cols) : uw0;
        device const uchar *us0 = ub + wb + ulong(r0) * s_stride;
        device const uchar *us1 = v1 ? (ub + wb + ulong(r1) * s_stride) : us0;
        for (uint g = lane; g < s_stride; g += 32u) {
            uint ge0 = uint(gs0[g]), ue0 = uint(us0[g]);
            float gsc0 = (ge0 == 0u) ? 5.8774718e-39f : as_type<float>(ge0 << 23);
            float usc0 = (ue0 == 0u) ? 5.8774718e-39f : as_type<float>(ue0 << 23);
            half dg0 = 0.0h, du0 = 0.0h, dg1 = 0.0h, du1 = 0.0h;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                uint xo = g * 8u + j * 4u;
                half4 a0 = use_tg ? xh4[xo + 0u] : half4(x4[xo + 0u]);
                half4 a1 = use_tg ? xh4[xo + 1u] : half4(x4[xo + 1u]);
                half4 a2 = use_tg ? xh4[xo + 2u] : half4(x4[xo + 2u]);
                half4 a3 = use_tg ? xh4[xo + 3u] : half4(x4[xo + 3u]);
                uint4 gp0 = gw0[g * 2u + j];
                uint4 up0 = uw0[g * 2u + j];
                dg0 += dot(quant_decode_fp8_u32(gp0.x), a0) + dot(quant_decode_fp8_u32(gp0.y), a1)
                     + dot(quant_decode_fp8_u32(gp0.z), a2) + dot(quant_decode_fp8_u32(gp0.w), a3);
                du0 += dot(quant_decode_fp8_u32(up0.x), a0) + dot(quant_decode_fp8_u32(up0.y), a1)
                     + dot(quant_decode_fp8_u32(up0.z), a2) + dot(quant_decode_fp8_u32(up0.w), a3);
                if (v1) {
                    uint4 gp1 = gw1[g * 2u + j];
                    uint4 up1 = uw1[g * 2u + j];
                    dg1 += dot(quant_decode_fp8_u32(gp1.x), a0) + dot(quant_decode_fp8_u32(gp1.y), a1)
                         + dot(quant_decode_fp8_u32(gp1.z), a2) + dot(quant_decode_fp8_u32(gp1.w), a3);
                    du1 += dot(quant_decode_fp8_u32(up1.x), a0) + dot(quant_decode_fp8_u32(up1.y), a1)
                         + dot(quant_decode_fp8_u32(up1.z), a2) + dot(quant_decode_fp8_u32(up1.w), a3);
                }
            }
            ag0 = fma(float(dg0), gsc0, ag0);
            au0 = fma(float(du0), usc0, au0);
            if (v1) {
                uint ge1 = uint(gs1[g]), ue1 = uint(us1[g]);
                float gsc1 = (ge1 == 0u) ? 5.8774718e-39f : as_type<float>(ge1 << 23);
                float usc1 = (ue1 == 0u) ? 5.8774718e-39f : as_type<float>(ue1 << 23);
                ag1 = fma(float(dg1), gsc1, ag1);
                au1 = fma(float(du1), usc1, au1);
            }
        }
    } else if (use_tg && (cols & 63u) == 0u) {
        device const uchar *gb = reinterpret_cast<device const uchar *>(ep.gate_addr);
        device const uchar *ub = reinterpret_cast<device const uchar *>(ep.up_addr);
        ulong wb = ulong(p.inter) * (cols >> 1);
        ulong sb = ulong(p.inter) * (cols >> 6) * 2u;
        uint w_st = cols >> 3;
        uint g_st = cols >> 6;
        device const uint *gw0 = reinterpret_cast<device const uint *>(gb) + ulong(r0) * w_st;
        device const uint *gw1 = v1 ? (reinterpret_cast<device const uint *>(gb) + ulong(r1) * w_st) : gw0;
        device const uint *uw0 = reinterpret_cast<device const uint *>(ub) + ulong(r0) * w_st;
        device const uint *uw1 = v1 ? (reinterpret_cast<device const uint *>(ub) + ulong(r1) * w_st) : uw0;
        device const ushort *gs0 = reinterpret_cast<device const ushort *>(gb + wb) + ulong(r0) * g_st;
        device const ushort *gs1 = v1 ? (reinterpret_cast<device const ushort *>(gb + wb) + ulong(r1) * g_st) : gs0;
        device const ushort *gb0 = reinterpret_cast<device const ushort *>(gb + wb + sb) + ulong(r0) * g_st;
        device const ushort *gb1 = v1 ? (reinterpret_cast<device const ushort *>(gb + wb + sb) + ulong(r1) * g_st) : gb0;
        device const ushort *us0 = reinterpret_cast<device const ushort *>(ub + wb) + ulong(r0) * g_st;
        device const ushort *us1 = v1 ? (reinterpret_cast<device const ushort *>(ub + wb) + ulong(r1) * g_st) : us0;
        device const ushort *ub0 = reinterpret_cast<device const ushort *>(ub + wb + sb) + ulong(r0) * g_st;
        device const ushort *ub1 = v1 ? (reinterpret_cast<device const ushort *>(ub + wb + sb) + ulong(r1) * g_st) : ub0;
        uint lane_in_g = lane & 7u;
        uint g_in_iter = lane >> 3;
        for (uint col = 0u; col < cols; col += 256u) {
            uint wi = (col >> 3) + lane;
            if (wi < w_st) {
                uint gi = (col >> 6) + g_in_iter;
                half4 xa = xh4[wi * 2u];
                half4 xb = xh4[wi * 2u + 1u];
                #define GU_AFF_STEP(ACC, WP, SP, BP) do { \
                    uint pw = (WP)[wi]; \
                    half4 na = half4(pw & 15u, (pw >> 4) & 15u, (pw >> 8) & 15u, (pw >> 12) & 15u); \
                    half4 nb = half4((pw >> 16) & 15u, (pw >> 20) & 15u, (pw >> 24) & 15u, pw >> 28); \
                    (ACC) = fma(float(dot(na, xa) + dot(nb, xb)), unpack_bf16_1((SP)[gi]), (ACC)); \
                    if (lane_in_g == 0u) (ACC) = fma(x_gsum[gi], unpack_bf16_1((BP)[gi]), (ACC)); \
                } while (0)
                GU_AFF_STEP(ag0, gw0, gs0, gb0);
                GU_AFF_STEP(au0, uw0, us0, ub0);
                if (v1) {
                    GU_AFF_STEP(ag1, gw1, gs1, gb1);
                    GU_AFF_STEP(au1, uw1, us1, ub1);
                }
                #undef GU_AFF_STEP
            }
        }
    } else {
        device const float *xt = x + ulong(t) * cols;
        float g0 = ops_moe_dot_row(ep.gate_addr, r0, cols, p.inter, p.fmt, xt, lane) * ep.gate_scale2;
        float u0 = ops_moe_dot_row(ep.up_addr,   r0, cols, p.inter, p.fmt, xt, lane) * ep.up_scale2;
        if (lane == 0u) mid[ulong(slot) * p.inter + r0] = half(ops_moe_act(g0, u0, p.act_mode, p.gate_cap, p.up_cap));
        if (v1) {
            float g1 = ops_moe_dot_row(ep.gate_addr, r1, cols, p.inter, p.fmt, xt, lane) * ep.gate_scale2;
            float u1 = ops_moe_dot_row(ep.up_addr,   r1, cols, p.inter, p.fmt, xt, lane) * ep.up_scale2;
            if (lane == 0u) mid[ulong(slot) * p.inter + r1] = half(ops_moe_act(g1, u1, p.act_mode, p.gate_cap, p.up_cap));
        }
        return;
    }
    float g0 = simd_sum(ag0) * ep.gate_scale2;
    float u0 = simd_sum(au0) * ep.up_scale2;
    if (lane == 0u) {
        mid[ulong(slot) * p.inter + r0] = half(ops_moe_act(g0, u0, p.act_mode, p.gate_cap, p.up_cap));
    }
    if (v1) {
        float g1 = simd_sum(ag1) * ep.gate_scale2;
        float u1 = simd_sum(au1) * ep.up_scale2;
        if (lane == 0u) {
            mid[ulong(slot) * p.inter + r1] = half(ops_moe_act(g1, u1, p.act_mode, p.gate_cap, p.up_cap));
        }
    }
}

// High-BW decode routed MoE down_proj + weighted combine:
// 4 consecutive rows/TG x `top_k` SIMDs (each SIMD handles 1 expert across 4 rows,
// reading compact FP16 `mid` ONCE across all 4 rows -> 8x less `mid` traffic & 4x fewer barriers!).
// Grid: ((hidden + 3) / 4, count, 1), TG = top_k * 32.
kernel void ops_moe_down_combine_par(device const half *mid [[buffer(0)]],
                                     device const uint *top_ids [[buffer(1)]],
                                     device const float *top_wts [[buffer(2)]],
                                     device const OpsMoePlanePtr *planes [[buffer(3)]],
                                     device float *out [[buffer(4)]],
                                     constant OpsMoeParams &p [[buffer(5)]],
                                     uint2 tgid [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[4][8];
    uint r0 = tgid.x * 4u;
    uint t = tgid.y;
    if (r0 >= p.hidden || t >= p.count || sg >= p.top_k) return;
    uint n_rows = min(4u, p.hidden - r0);
    ulong slot = ulong(t) * p.top_k + sg;
    uint eid = top_ids[slot];
    float scale_out = top_wts[slot];
    OpsMoePlanePtr ep = planes[eid];
    scale_out *= ep.down_scale2;
    uint cols = p.inter;
    device const half4 *m4 = reinterpret_cast<device const half4 *>(mid + slot * cols);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (p.fmt == 0u) {
        device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
        ulong wb = ulong(p.hidden) * (cols >> 1);
        uint r_stride = cols >> 1;
        uint s_stride = cols >> 4;
        device const uint2 *w0 = reinterpret_cast<device const uint2 *>(db + ulong(r0 + 0u) * r_stride);
        device const uint2 *w1 = (n_rows > 1u) ? reinterpret_cast<device const uint2 *>(db + ulong(r0 + 1u) * r_stride) : w0;
        device const uint2 *w2 = (n_rows > 2u) ? reinterpret_cast<device const uint2 *>(db + ulong(r0 + 2u) * r_stride) : w0;
        device const uint2 *w3 = (n_rows > 3u) ? reinterpret_cast<device const uint2 *>(db + ulong(r0 + 3u) * r_stride) : w0;
        device const uchar *s0 = db + wb + ulong(r0 + 0u) * s_stride;
        device const uchar *s1 = (n_rows > 1u) ? (db + wb + ulong(r0 + 1u) * s_stride) : s0;
        device const uchar *s2 = (n_rows > 2u) ? (db + wb + ulong(r0 + 2u) * s_stride) : s0;
        device const uchar *s3 = (n_rows > 3u) ? (db + wb + ulong(r0 + 3u) * s_stride) : s0;
        for (uint g = lane; g < s_stride; g += 32u) {
            uint mo = g * 4u;
            half4 x0 = m4[mo + 0u], x1 = m4[mo + 1u], x2 = m4[mo + 2u], x3 = m4[mo + 3u];
            #define DN4_NVFP4(ACC, WP, SP) do { \
                uint2 pk = (WP)[g]; \
                half d = dot(quant_decode_fp4_u16(ushort(pk.x & 0xFFFFu)), x0) \
                       + dot(quant_decode_fp4_u16(ushort(pk.x >> 16)),    x1) \
                       + dot(quant_decode_fp4_u16(ushort(pk.y & 0xFFFFu)), x2) \
                       + dot(quant_decode_fp4_u16(ushort(pk.y >> 16)),    x3); \
                (ACC) = fma(float(d), float(kQuantFp8E4M3[(SP)[g]]), (ACC)); \
            } while (0)
            DN4_NVFP4(a0, w0, s0);
            if (n_rows > 1u) { DN4_NVFP4(a1, w1, s1); }
            if (n_rows > 2u) { DN4_NVFP4(a2, w2, s2); }
            if (n_rows > 3u) { DN4_NVFP4(a3, w3, s3); }
            #undef DN4_NVFP4
        }
    } else if (p.fmt == 1u) {
        device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
        ulong wb = ulong(p.hidden) * cols;
        uint s_stride = cols >> 5;
        device const uint4 *w0 = reinterpret_cast<device const uint4 *>(db + ulong(r0 + 0u) * cols);
        device const uint4 *w1 = (n_rows > 1u) ? reinterpret_cast<device const uint4 *>(db + ulong(r0 + 1u) * cols) : w0;
        device const uint4 *w2 = (n_rows > 2u) ? reinterpret_cast<device const uint4 *>(db + ulong(r0 + 2u) * cols) : w0;
        device const uint4 *w3 = (n_rows > 3u) ? reinterpret_cast<device const uint4 *>(db + ulong(r0 + 3u) * cols) : w0;
        device const uchar *s0 = db + wb + ulong(r0 + 0u) * s_stride;
        device const uchar *s1 = (n_rows > 1u) ? (db + wb + ulong(r0 + 1u) * s_stride) : s0;
        device const uchar *s2 = (n_rows > 2u) ? (db + wb + ulong(r0 + 2u) * s_stride) : s0;
        device const uchar *s3 = (n_rows > 3u) ? (db + wb + ulong(r0 + 3u) * s_stride) : s0;
        for (uint g = lane; g < s_stride; g += 32u) {
            half d0 = 0.0h, d1 = 0.0h, d2 = 0.0h, d3 = 0.0h;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                uint mo = g * 8u + j * 4u;
                half4 x0 = m4[mo + 0u], x1 = m4[mo + 1u], x2 = m4[mo + 2u], x3 = m4[mo + 3u];
                uint4 pk0 = w0[g * 2u + j];
                d0 += dot(quant_decode_fp8_u32(pk0.x), x0) + dot(quant_decode_fp8_u32(pk0.y), x1)
                    + dot(quant_decode_fp8_u32(pk0.z), x2) + dot(quant_decode_fp8_u32(pk0.w), x3);
                if (n_rows > 1u) {
                    uint4 pk1 = w1[g * 2u + j];
                    d1 += dot(quant_decode_fp8_u32(pk1.x), x0) + dot(quant_decode_fp8_u32(pk1.y), x1)
                        + dot(quant_decode_fp8_u32(pk1.z), x2) + dot(quant_decode_fp8_u32(pk1.w), x3);
                }
                if (n_rows > 2u) {
                    uint4 pk2 = w2[g * 2u + j];
                    d2 += dot(quant_decode_fp8_u32(pk2.x), x0) + dot(quant_decode_fp8_u32(pk2.y), x1)
                        + dot(quant_decode_fp8_u32(pk2.z), x2) + dot(quant_decode_fp8_u32(pk2.w), x3);
                }
                if (n_rows > 3u) {
                    uint4 pk3 = w3[g * 2u + j];
                    d3 += dot(quant_decode_fp8_u32(pk3.x), x0) + dot(quant_decode_fp8_u32(pk3.y), x1)
                        + dot(quant_decode_fp8_u32(pk3.z), x2) + dot(quant_decode_fp8_u32(pk3.w), x3);
                }
            }
            uint e0 = uint(s0[g]); a0 = fma(float(d0), (e0 == 0u) ? 5.8774718e-39f : as_type<float>(e0 << 23), a0);
            if (n_rows > 1u) { uint e1 = uint(s1[g]); a1 = fma(float(d1), (e1 == 0u) ? 5.8774718e-39f : as_type<float>(e1 << 23), a1); }
            if (n_rows > 2u) { uint e2 = uint(s2[g]); a2 = fma(float(d2), (e2 == 0u) ? 5.8774718e-39f : as_type<float>(e2 << 23), a2); }
            if (n_rows > 3u) { uint e3 = uint(s3[g]); a3 = fma(float(d3), (e3 == 0u) ? 5.8774718e-39f : as_type<float>(e3 << 23), a3); }
        }
    } else {
        device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
        ulong wb = ulong(p.hidden) * (cols >> 1);
        ulong sb = ulong(p.hidden) * (cols >> 6) * 2u;
        uint w_st = cols >> 3;
        uint g_st = cols >> 6;
        device const uint *w0 = reinterpret_cast<device const uint *>(db) + ulong(r0 + 0u) * w_st;
        device const uint *w1 = (n_rows > 1u) ? (reinterpret_cast<device const uint *>(db) + ulong(r0 + 1u) * w_st) : w0;
        device const uint *w2 = (n_rows > 2u) ? (reinterpret_cast<device const uint *>(db) + ulong(r0 + 2u) * w_st) : w0;
        device const uint *w3 = (n_rows > 3u) ? (reinterpret_cast<device const uint *>(db) + ulong(r0 + 3u) * w_st) : w0;
        device const ushort *sc_all = reinterpret_cast<device const ushort *>(db + wb);
        device const ushort *bi_all = reinterpret_cast<device const ushort *>(db + wb + sb);
        for (uint col = 0u; col < cols; col += 256u) {
            uint wi = (col >> 3) + lane;
            if (wi < w_st) {
                uint gi = (col >> 6) + (lane >> 3);
                half4 xa = m4[wi * 2u], xb = m4[wi * 2u + 1u];
                #define DN4_AFF(ACC, WP, RIDX) do { \
                    uint pw = (WP)[wi]; \
                    float sc = unpack_bf16_1(sc_all[ulong(RIDX) * g_st + gi]); \
                    float bi = unpack_bf16_1(bi_all[ulong(RIDX) * g_st + gi]); \
                    half4 wa = half4(pw & 15u, (pw >> 4) & 15u, (pw >> 8) & 15u, (pw >> 12) & 15u) * half(sc) + half(bi); \
                    half4 wb4 = half4((pw >> 16) & 15u, (pw >> 20) & 15u, (pw >> 24) & 15u, pw >> 28) * half(sc) + half(bi); \
                    (ACC) += float(dot(wa, xa) + dot(wb4, xb)); \
                } while (0)
                DN4_AFF(a0, w0, r0 + 0u);
                if (n_rows > 1u) { DN4_AFF(a1, w1, r0 + 1u); }
                if (n_rows > 2u) { DN4_AFF(a2, w2, r0 + 2u); }
                if (n_rows > 3u) { DN4_AFF(a3, w3, r0 + 3u); }
                #undef DN4_AFF
            }
        }
    }

    a0 = simd_sum(a0) * scale_out;
    if (n_rows > 1u) a1 = simd_sum(a1) * scale_out;
    if (n_rows > 2u) a2 = simd_sum(a2) * scale_out;
    if (n_rows > 3u) a3 = simd_sum(a3) * scale_out;
    if (lane == 0u) {
        partials[0][sg] = a0;
        partials[1][sg] = a1;
        partials[2][sg] = a2;
        partials[3][sg] = a3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        ulong obase = ulong(t) * p.hidden + r0;
        for (uint r = 0u; r < n_rows; ++r) {
            float tot = simd_sum((lane < p.top_k) ? partials[r][lane] : 0.0f);
            if (lane == 0u) out[obase + r] = tot;
        }
    }
}

// Fallback decode down_proj + combine for top_k > 8 (reads FP16 `mid`).
kernel void ops_moe_down_combine(device const half *mid [[buffer(0)]],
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
    uint cols = p.inter;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint eid = top_ids[sbase + k];
        float wt = top_wts[sbase + k];
        OpsMoePlanePtr ep = planes[eid];
        device const half4 *m4 = reinterpret_cast<device const half4 *>(mid + (sbase + k) * cols);
        float acc = 0.0f;
        if (p.fmt == 0u) {
            device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
            ulong wb = ulong(p.hidden) * (cols >> 1);
            device const uint2 *dw64 = reinterpret_cast<device const uint2 *>(db + ulong(row) * (cols >> 1));
            device const uchar *ds = db + wb + ulong(row) * (cols >> 4);
            for (uint g = lane; g < (cols >> 4); g += 32u) {
                uint2 pk = dw64[g];
                half d = dot(quant_decode_fp4_u16(ushort(pk.x & 0xFFFFu)), m4[g * 4u + 0u])
                       + dot(quant_decode_fp4_u16(ushort(pk.x >> 16)),    m4[g * 4u + 1u])
                       + dot(quant_decode_fp4_u16(ushort(pk.y & 0xFFFFu)), m4[g * 4u + 2u])
                       + dot(quant_decode_fp4_u16(ushort(pk.y >> 16)),    m4[g * 4u + 3u]);
                acc = fma(float(d), float(kQuantFp8E4M3[ds[g]]), acc);
            }
        } else if (p.fmt == 1u) {
            device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
            ulong wb = ulong(p.hidden) * cols;
            device const uint4 *dw128 = reinterpret_cast<device const uint4 *>(db + ulong(row) * cols);
            device const uchar *ds = db + wb + ulong(row) * (cols >> 5);
            for (uint g = lane; g < (cols >> 5); g += 32u) {
                uint e = uint(ds[g]);
                float sc = (e == 0u) ? 5.8774718e-39f : as_type<float>(e << 23);
                half d = 0.0h;
                for (uint j = 0u; j < 2u; ++j) {
                    uint4 pk = dw128[g * 2u + j];
                    uint mo = g * 8u + j * 4u;
                    d += dot(quant_decode_fp8_u32(pk.x), m4[mo + 0u]) + dot(quant_decode_fp8_u32(pk.y), m4[mo + 1u])
                       + dot(quant_decode_fp8_u32(pk.z), m4[mo + 2u]) + dot(quant_decode_fp8_u32(pk.w), m4[mo + 3u]);
                }
                acc = fma(float(d), sc, acc);
            }
        } else {
            device const uchar *db = reinterpret_cast<device const uchar *>(ep.down_addr);
            ulong wb = ulong(p.hidden) * (cols >> 1);
            ulong sb = ulong(p.hidden) * (cols >> 6) * 2u;
            device const uint *w32 = reinterpret_cast<device const uint *>(db + ulong(row) * (cols >> 1));
            device const ushort *sc = reinterpret_cast<device const ushort *>(db + wb) + ulong(row) * (cols >> 6);
            device const ushort *bi = reinterpret_cast<device const ushort *>(db + wb + sb) + ulong(row) * (cols >> 6);
            for (uint col = 0u; col < cols; col += 256u) {
                uint wi = (col >> 3) + lane;
                if (wi < (cols >> 3)) {
                    uint gi = (col >> 6) + (lane >> 3);
                    uint pw = w32[wi];
                    float s = unpack_bf16_1(sc[gi]);
                    float b = unpack_bf16_1(bi[gi]);
                    half4 wa = half4(pw & 15u, (pw >> 4) & 15u, (pw >> 8) & 15u, (pw >> 12) & 15u) * half(s) + half(b);
                    half4 wb4 = half4((pw >> 16) & 15u, (pw >> 20) & 15u, (pw >> 24) & 15u, pw >> 28) * half(s) + half(b);
                    acc += float(dot(wa, m4[wi * 2u]) + dot(wb4, m4[wi * 2u + 1u]));
                }
            }
        }
        tot += simd_sum(acc) * (wt * ep.down_scale2);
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

// Batched grouped MoE gate+up+act (zero stack spill: pure register accumulators + FP16 mid!).
kernel void ops_moe_grouped_gate_up(device const float *x [[buffer(0)]],
                                    device const uint *sorted_slots [[buffer(1)]],
                                    device const OpsMoeBucket *buckets [[buffer(2)]],
                                    device const OpsMoePlanePtr *planes [[buffer(3)]],
                                    device half *mid [[buffer(4)]],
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
        if (lane == 0u) mid[ulong(SL) * p.inter + row] = half(ops_moe_act(gv, uv, p.act_mode, p.gate_cap, p.up_cap)); \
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

// Batched grouped MoE down_proj (reads compact FP16 mid, writes compact FP16 slot_out!).
kernel void ops_moe_grouped_down(device const half *mid [[buffer(0)]],
                                 device const uint *sorted_slots [[buffer(1)]],
                                 device const float *top_wts [[buffer(2)]],
                                 device const OpsMoeBucket *buckets [[buffer(3)]],
                                 device const OpsMoePlanePtr *planes [[buffer(4)]],
                                 device half *slot_out [[buffer(5)]],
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
    device const half4 *m4p = reinterpret_cast<device const half4 *>(mid);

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
                a##K += float(dot(w0, m4p[(BASE) + mo + 0u]) + dot(w1, m4p[(BASE) + mo + 1u]) \
                            + dot(w2, m4p[(BASE) + mo + 2u]) + dot(w3, m4p[(BASE) + mo + 3u])); \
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
                    a##K += dot(w0, float4(m4p[(BASE) + mo])) + dot(w1, float4(m4p[(BASE) + mo + 1u])); \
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
                    a##K += dot(wa, float4(m4p[(BASE) + mo])) + dot(wb4, float4(m4p[(BASE) + mo + 1u])); \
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
        if (lane == 0u) slot_out[ulong(SL) * p.hidden + row] = half(v); \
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

// Sum top_k per-slot FP16 outputs into FP32 out[count, hidden] (float4 vectorized when hidden % 4 == 0).
kernel void ops_moe_slot_reduce(device const half *slot_out [[buffer(0)]],
                                device float *out [[buffer(1)]],
                                constant OpsMoeParams &p [[buffer(2)]],
                                uint2 gid [[thread_position_in_grid]]) {
    uint t = gid.y;
    if (t >= p.count) return;
    ulong sbase = ulong(t) * p.top_k;
    if ((p.hidden & 3u) == 0u) {
        uint h4 = p.hidden >> 2;
        uint d4 = gid.x;
        if (d4 >= h4) return;
        device const half4 *s4 = reinterpret_cast<device const half4 *>(slot_out);
        device float4 *o4 = reinterpret_cast<device float4 *>(out);
        float4 sum = float4(0.0f);
        for (uint k = 0u; k < p.top_k; ++k) {
            sum += float4(s4[(sbase + k) * h4 + d4]);
        }
        o4[ulong(t) * h4 + d4] = sum;
        return;
    }
    uint d = gid.x;
    if (d >= p.hidden) return;
    float sum = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        sum += float(slot_out[(sbase + k) * p.hidden + d]);
    }
    out[ulong(t) * p.hidden + d] = sum;
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// ============================================================================
// Metal 4.1 Hardware NAX Dense BF16 GEMM (BM=64 BN=64 BK=32, 8 KB SRAM = 3 TG/core!)
// Shared across all ops-based architectures (routers, controllers, dense heads/projections).
// ============================================================================
kernel void ops_dense_bf16_gemm_nax(device const float *x [[buffer(0)]],
                                    device const ushort *w [[buffer(1)]],
                                    device float *y [[buffer(2)]],
                                    constant OpsDenseParams &p [[buffer(3)]],
                                    uint2 tgid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    uint n0 = tgid.x * 64u;
    uint t0 = tgid.y * 64u;
    if (n0 >= p.rows || t0 >= p.count) return;
    threadgroup half A_tg[64 * 32]; // 4 KB
    threadgroup half W_tg[64 * 32]; // 4 KB

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        64, 64, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>(A_tg, extents<int, 32, 64>());
    auto tW = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>(W_tg, extents<int, 32, 64>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    uint row_loc = tid >> 1; // 0..63
    uint chunk   = tid & 1u; // 0..1 (16 elems each)
    uint cols4 = p.cols >> 2;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    device const ushort4 *w4 = reinterpret_cast<device const ushort4 *>(w);
    bool a_valid = (t0 + row_loc) < p.count;
    bool w_valid = (n0 + row_loc) < p.rows;
    ulong a_base = a_valid ? (ulong(t0 + row_loc) * cols4) : 0ul;
    ulong w_base = w_valid ? (ulong(n0 + row_loc) * cols4) : 0ul;
    threadgroup half4 *ad = reinterpret_cast<threadgroup half4 *>(A_tg + row_loc * 32u + chunk * 16u);
    threadgroup half4 *wd = reinterpret_cast<threadgroup half4 *>(W_tg + row_loc * 32u + chunk * 16u);

    for (uint k0 = 0u; k0 < p.cols; k0 += 32u) {
        uint k4 = (k0 >> 2) + chunk * 4u;
        if (a_valid) {
            ad[0] = half4(x4[a_base + k4 + 0u]);
            ad[1] = half4(x4[a_base + k4 + 1u]);
            ad[2] = half4(x4[a_base + k4 + 2u]);
            ad[3] = half4(x4[a_base + k4 + 3u]);
        } else {
            ad[0] = half4(0.0h); ad[1] = half4(0.0h); ad[2] = half4(0.0h); ad[3] = half4(0.0h);
        }
        if (w_valid) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                ushort4 bw = w4[w_base + k4 + j];
                wd[j] = half4(unpack_bf16_1(bw.x), unpack_bf16_1(bw.y),
                              unpack_bf16_1(bw.z), unpack_bf16_1(bw.w));
            }
        } else {
            wd[0] = half4(0.0h); wd[1] = half4(0.0h); wd[2] = half4(0.0h); wd[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tW, acc);
        if (k0 + 32u < p.cols) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint c = uint(idx[0]);
            uint m = uint(idx[1]);
            if (t0 + m < p.count && n0 + c < p.rows) {
                y[ulong(t0 + m) * p.rows + n0 + c] = acc[i];
            }
        }
    }
}

// Gather input activations `x[count, hidden]` into contiguous sorted-bucket `half` layout
// `x_sorted[n_slots, hidden]` once before NAX grouped MoE (eliminates 18x random gathers + FP32->FP16 casts!).
kernel void ops_moe_gather_x(device const float *x [[buffer(0)]],
                             device const uint *sorted_slots [[buffer(1)]],
                             device half *x_sorted [[buffer(2)]],
                             constant OpsMoeParams &p [[buffer(3)]],
                             uint2 gid [[thread_position_in_grid]]) {
    uint d4 = gid.x;
    uint pos = gid.y;
    uint cols4 = p.hidden >> 2;
    uint n_slots = p.count * p.top_k;
    if (d4 >= cols4 || pos >= n_slots) return;
    uint tok = sorted_slots[pos] / p.top_k;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    device half4 *xs4 = reinterpret_cast<device half4 *>(x_sorted);
    xs4[ulong(pos) * cols4 + d4] = half4(x4[ulong(tok) * cols4 + d4]);
}

// ============================================================================
// Metal 4.1 Hardware NAX Grouped MoE Prefill v3 (BM=64 BN=64 BK=64 NSG=8)
// Direct `device half` tensor reads (0 A_tg SRAM, 16.0 KB double-buffered W_tg = 2 TG/core!),
// 1-pass 256-thread weight dequant, zero register spill (16 floats/thread/acc), contiguous mid_sorted!
// ============================================================================

inline void ops_load_moe_w64x64_256(uint64_t base_addr, uint fmt, uint rows, uint cols,
                                    uint n0, uint k0, threadgroup half *W_tg, uint tid) {
    uint r_loc = tid >> 2; // 0..63 (all 64 rows in ONE single pass!)
    uint chunk = tid & 3u; // 0..3 (4 chunks x 16 elems = 64 cols)
    uint rg = min(n0 + r_loc, rows - 1u);
    device const uchar *wb = reinterpret_cast<device const uchar *>(base_addr);
    threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_loc * 64u + chunk * 16u);
    if (fmt == 0u) {
        ulong w_bytes = ulong(rows) * (cols >> 1);
        uint g = (k0 >> 4) + chunk;
        device const uint2 *w64 = reinterpret_cast<device const uint2 *>(wb + ulong(rg) * (cols >> 1));
        half sc = kQuantFp8E4M3[wb[w_bytes + ulong(rg) * (cols >> 4) + g]];
        uint2 pk = w64[g];
        dst4[0] = quant_decode_fp4_u16(ushort(pk.x & 0xFFFFu)) * sc;
        dst4[1] = quant_decode_fp4_u16(ushort(pk.x >> 16)) * sc;
        dst4[2] = quant_decode_fp4_u16(ushort(pk.y & 0xFFFFu)) * sc;
        dst4[3] = quant_decode_fp4_u16(ushort(pk.y >> 16)) * sc;
    } else if (fmt == 1u) {
        ulong w_bytes = ulong(rows) * cols;
        uint g = (k0 >> 5) + (chunk >> 1);
        uint vec16 = (k0 >> 4) + chunk;
        device const uint4 *w128 = reinterpret_cast<device const uint4 *>(wb + ulong(rg) * cols);
        uint e = uint(wb[w_bytes + ulong(rg) * (cols >> 5) + g]);
        half sc = (e == 0u) ? half(0.0h) : half(as_type<float>(e << 23));
        uint4 pk = w128[vec16];
        dst4[0] = quant_decode_fp8_u32(pk.x) * sc;
        dst4[1] = quant_decode_fp8_u32(pk.y) * sc;
        dst4[2] = quant_decode_fp8_u32(pk.z) * sc;
        dst4[3] = quant_decode_fp8_u32(pk.w) * sc;
    } else {
        ulong w_bytes = ulong(rows) * (cols >> 1);
        ulong s_bytes = ulong(rows) * (cols >> 6) * 2u;
        uint g = k0 >> 6;
        uint col_u16 = (k0 + chunk * 16u) >> 2;
        device const ushort *sc_all = reinterpret_cast<device const ushort *>(wb + w_bytes);
        device const ushort *bi_all = reinterpret_cast<device const ushort *>(wb + w_bytes + s_bytes);
        device const ushort *wr = reinterpret_cast<device const ushort *>(wb + ulong(rg) * (cols >> 1));
        ulong sb_idx = ulong(rg) * (cols >> 6) + g;
        half sc = half(unpack_bf16_1(sc_all[sb_idx]));
        half bi = half(unpack_bf16_1(bi_all[sb_idx]));
        ushort4 pk = *reinterpret_cast<device const ushort4 *>(wr + col_u16);
        dst4[0] = half4(pk.x & 15u, (pk.x >> 4) & 15u, (pk.x >> 8) & 15u, (pk.x >> 12) & 15u) * sc + bi;
        dst4[1] = half4(pk.y & 15u, (pk.y >> 4) & 15u, (pk.y >> 8) & 15u, (pk.y >> 12) & 15u) * sc + bi;
        dst4[2] = half4(pk.z & 15u, (pk.z >> 4) & 15u, (pk.z >> 8) & 15u, (pk.z >> 12) & 15u) * sc + bi;
        dst4[3] = half4(pk.w & 15u, (pk.w >> 4) & 15u, (pk.w >> 8) & 15u, (pk.w >> 12) & 15u) * sc + bi;
    }
}

kernel void ops_moe_grouped_gate_up_nax(device half *x_sorted [[buffer(0)]],
                                        device const uint *sorted_slots [[buffer(1)]],
                                        device const OpsMoeBucket *buckets [[buffer(2)]],
                                        device const OpsMoePlanePtr *planes [[buffer(3)]],
                                        device half *mid_sorted [[buffer(4)]],
                                        constant OpsMoeParams &p [[buffer(5)]],
                                        device const uint *bucket_meta [[buffer(6)]],
                                        uint2 tgid [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    (void)sorted_slots;
    uint n_bkts = (p.fixed_buckets > 0u) ? p.fixed_buckets : bucket_meta[0];
    if (tgid.y >= n_bkts) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.inter) return;
    OpsMoeBucket bk = buckets[tgid.y];
    uint n = min(bk.len, 64u);
    if (n == 0u) return;
    OpsMoePlanePtr ep = planes[bk.expert_id];

    // Exactly 16.0 KB SRAM (W[0] gate + W[1] up) -> fits 2 TGs/core, zero A_tg staging!
    threadgroup half W_tg[2][64 * 64];

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        64, 64, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<8>> op;

    int K = int(p.hidden);
    device half *a_base = x_sorted + ulong(bk.start) * p.hidden;
    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        a_base, dextents<int, 2>(64, int(n)), array<int, 2>{1, K});
    auto tW0 = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(W_tg[0], extents<int, 64, 64>());
    auto tW1 = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(W_tg[1], extents<int, 64, 64>());
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) acc_g[i] = 0.0f;
        if (acc_u.is_valid_element(i)) acc_u[i] = 0.0f;
    }

    ops_load_moe_w64x64_256(ep.gate_addr, p.fmt, p.inter, p.hidden, n0, 0u, W_tg[0], tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.hidden; k0 += 64u) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            a_base + k0, dextents<int, 2>(64, int(n)), array<int, 2>{1, K});
        op.run(tA, tW0, acc_g);
        ops_load_moe_w64x64_256(ep.up_addr, p.fmt, p.inter, p.hidden, n0, k0, W_tg[1], tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tW1, acc_u);
        uint nk = k0 + 64u;
        if (nk < p.hidden) {
            ops_load_moe_w64x64_256(ep.gate_addr, p.fmt, p.inter, p.hidden, n0, nk, W_tg[0], tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Direct zero-SRAM epilogue -> 100% contiguous writes into `mid_sorted[bk.start + m, n0 + c]`!
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) {
            auto idx = acc_g.get_multidimensional_index(i);
            uint c = uint(idx[0]);
            uint m = uint(idx[1]);
            if (m < n && n0 + c < p.inter) {
                float gv = acc_g[i] * ep.gate_scale2;
                float uv = acc_u[i] * ep.up_scale2;
                mid_sorted[ulong(bk.start + m) * p.inter + n0 + c] =
                    half(ops_moe_act(gv, uv, p.act_mode, p.gate_cap, p.up_cap));
            }
        }
    }
}

kernel void ops_moe_grouped_down_nax(device half *mid_sorted [[buffer(0)]],
                                     device const uint *sorted_slots [[buffer(1)]],
                                     device const float *top_wts [[buffer(2)]],
                                     device const OpsMoeBucket *buckets [[buffer(3)]],
                                     device const OpsMoePlanePtr *planes [[buffer(4)]],
                                     device half *slot_out [[buffer(5)]],
                                     constant OpsMoeParams &p [[buffer(6)]],
                                     device const uint *bucket_meta [[buffer(7)]],
                                     uint2 tgid [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    uint n_bkts = (p.fixed_buckets > 0u) ? p.fixed_buckets : bucket_meta[0];
    if (tgid.y >= n_bkts) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.hidden) return;
    OpsMoeBucket bk = buckets[tgid.y];
    uint n = min(bk.len, 64u);
    if (n == 0u) return;
    OpsMoePlanePtr ep = planes[bk.expert_id];

    // Exactly 16.0 KB double-buffered W_tg -> 2 TGs/core, 1 barrier/k0, 18 iterations for inter=1152!
    threadgroup half W_tg[2][64 * 64];

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        64, 64, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<8>> op;

    int K = int(p.inter);
    device half *m_base = mid_sorted + ulong(bk.start) * p.inter;
    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        m_base, dextents<int, 2>(64, int(n)), array<int, 2>{1, K});
    auto tW0 = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(W_tg[0], extents<int, 64, 64>());
    auto tW1 = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(W_tg[1], extents<int, 64, 64>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    ops_load_moe_w64x64_256(ep.down_addr, p.fmt, p.hidden, p.inter, n0, 0u, W_tg[0], tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.inter; k0 += 64u) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            m_base + k0, dextents<int, 2>(64, int(n)), array<int, 2>{1, K});
        if (buf == 0u) op.run(tA, tW0, acc);
        else           op.run(tA, tW1, acc);
        uint nk = k0 + 64u;
        if (nk < p.inter) {
            uint nb = buf ^ 1u;
            ops_load_moe_w64x64_256(ep.down_addr, p.fmt, p.hidden, p.inter, n0, nk, W_tg[nb], tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf = nb;
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint c = uint(idx[0]);
            uint m = uint(idx[1]);
            if (m < n && n0 + c < p.hidden) {
                uint sl = sorted_slots[bk.start + m];
                slot_out[ulong(sl) * p.hidden + n0 + c] = half(acc[i] * (top_wts[sl] * ep.down_scale2));
            }
        }
    }
}

// ============================================================================
// Metal 4.1 Hardware NAX FlashAttention (`ops_attn_flash_nax`)
// Shared across all ops-based architectures! Handles arbitrary GQA ratios
// (including gqa=3, gqa=8, etc.), head_dim = 64 or 128, FP16 & INT8 KV cache,
// full causal & circular sliding window, banded relative bias, attention sinks,
// and fused output sigmoid gating in 22.4 KB threadgroup SRAM (2x TG/core).
// ============================================================================
kernel void ops_attn_flash_nax(device const float *q_buf [[buffer(0)]],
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
    constexpr int BM = 32, BK = 64, BD = 64, NSG = 4;
    uint kh = tgid.y;
    if (kh >= p.nk) return;
    uint hd = p.head_dim;
    if (hd != 64u && hd != 128u) return;
    int d_chunks = int(hd >> 6);
    uint gqa = p.nq / p.nk;
    uint total_q = p.count * gqa;
    uint tile_q0 = tgid.x * uint(BM);
    if (tile_q0 >= total_q) return;

    threadgroup half tg_q[BM * 128];   // 8 KB
    threadgroup union {
        half kv[BK * BD];              // 8 KB (staged K or V chunk)
        float s[BM * BK];              // 8 KB (Q@K^T scores or O epilogue)
    } sh;
    threadgroup half tg_p[BM * BK];    // 4 KB
    threadgroup float tg_rq[BM * 16];  // 2 KB
    threadgroup float tg_m[BM];
    threadgroup float tg_l[BM];
    threadgroup float tg_alpha[BM];
    threadgroup uint tg_qpos[BM];
    threadgroup uint tg_klo[BM];

    uint first_t = tile_q0 / gqa;
    uint last_q = min(tile_q0 + uint(BM - 1), total_q - 1u);
    uint last_t = last_q / gqa;
    uint first_qpos = p.base_pos + first_t;
    uint tile_k_lo = (p.sliding > 0u && first_qpos + 1u > p.sliding) ? (first_qpos + 1u - p.sliding) : 0u;
    uint tile_k_hi = p.base_pos + last_t + 1u;

    // 1) Preload 32 flattened (t, h_local) queries (pre-scaled by p.scale) into tg_q + per-row meta.
    if (tid < uint(BM)) {
        uint qf = tile_q0 + tid;
        bool valid = qf < total_q;
        uint tr = valid ? (qf / gqa) : 0u;
        uint hr = valid ? (kh * gqa + (qf % gqa)) : 0u;
        uint qp = p.base_pos + tr;
        tg_qpos[tid] = qp;
        tg_klo[tid] = (p.sliding > 0u && qp + 1u > p.sliding) ? (qp + 1u - p.sliding) : 0u;
        tg_m[tid] = (valid && p.has_sink != 0u) ? sinks[ulong(tr) * p.nq + hr] : -INFINITY;
        tg_l[tid] = (valid && p.has_sink != 0u) ? 1.0f : 0.0f;
        tg_alpha[tid] = 0.0f;
    }
    uint hd4 = hd >> 2;
    device const float4 *q4 = reinterpret_cast<device const float4 *>(q_buf);
    threadgroup half4 *tg_q4 = reinterpret_cast<threadgroup half4 *>(tg_q);
    uint total_q4 = uint(BM) * hd4;
    for (uint idx = tid; idx < total_q4; idx += 128u) {
        uint r = idx / hd4;
        uint d4 = idx % hd4;
        uint qf = tile_q0 + r;
        if (qf < total_q) {
            uint tr = qf / gqa;
            uint hr = kh * gqa + (qf % gqa);
            tg_q4[idx] = half4(q4[(ulong(tr) * p.nq + hr) * hd4 + d4] * p.scale);
        } else {
            tg_q4[idx] = half4(0.0h);
        }
    }
    if (p.d_rel > 0u && p.d_rel <= 16u) {
        for (uint idx = tid; idx < uint(BM) * p.d_rel; idx += 128u) {
            uint r = idx / p.d_rel;
            uint rd = idx % p.d_rel;
            uint qf = tile_q0 + r;
            if (qf < total_q) {
                uint tr = qf / gqa;
                uint hr = kh * gqa + (qf % gqa);
                tg_rq[r * 16u + rd] = rel_q[(ulong(tr) * p.nq + hr) * p.d_rel + rd];
            } else {
                tg_rq[r * 16u + rd] = 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        BM, BK, BD, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        BM, BD, BK, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<NSG>> op_qk;
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<NSG>> op_pv;

    auto tQ0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        tg_q, dextents<int, 2>(BD, BM), array<int, 2>{1, int(hd)});
    auto tKV = tensor<threadgroup half, extents<int, BD, BK>, tensor_inline>(sh.kv, extents<int, BD, BK>());
    auto tP  = tensor<threadgroup half, extents<int, BK, BM>, tensor_inline>(tg_p, extents<int, BK, BM>());

    auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tKV), float>();
    auto o0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    auto o1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    uchar o_row[32];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) {
            o0[i] = 0.0f;
            o1[i] = 0.0f;
            o_row[i] = uchar(o0.get_multidimensional_index(i)[1]);
        }
    }

    device const half4 *kh4 = reinterpret_cast<device const half4 *>(k_cache);
    device const half4 *vh4 = reinterpret_cast<device const half4 *>(v_cache);
    device const char4 *ki4 = reinterpret_cast<device const char4 *>(k_cache);
    device const char4 *vi4 = reinterpret_cast<device const char4 *>(v_cache);
    threadgroup half4 *kv_tg4 = reinterpret_cast<threadgroup half4 *>(sh.kv);

    for (uint kb = tile_k_lo; kb < tile_k_hi; kb += uint(BK)) {
        uint n_k = min(uint(BK), tile_k_hi - kb);

        // 2) S = Q @ K^T via hardware Metal 4.1 NAX across d_chunks (1 or 2)
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
            if (s_acc.is_valid_element(i)) s_acc[i] = 0.0f;
        }
        for (int dc = 0; dc < d_chunks; ++dc) {
            uint d4_off = uint(dc) * 16u;
            // 128 threads load 64x64 half K chunk (1024 half4s = 8 iters/thread)
            for (uint vi = tid; vi < 1024u; vi += 128u) {
                uint j = vi >> 4;
                uint c4 = vi & 15u;
                if (j < n_k) {
                    uint kp = kb + j;
                    uint slot = (p.sliding > 0u) ? (kp % p.kv_cap) : kp;
                    ulong koff4 = (ulong(slot) * p.nk + kh) * hd4 + d4_off + c4;
                    if (p.kv_int8 == 0u) {
                        kv_tg4[vi] = kh4[koff4];
                    } else {
                        half ks = k_scales[ulong(slot) * p.nk + kh];
                        kv_tg4[vi] = half4(ki4[koff4]) * ks;
                    }
                } else {
                    kv_tg4[vi] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tQc = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
                tg_q + uint(dc) * 64u, dextents<int, 2>(BD, BM), array<int, 2>{1, int(hd)});
            op_qk.run(tQc, tKV, s_acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        auto tS = tensor<threadgroup float, extents<int, BK, BM>, tensor_inline>(sh.s, extents<int, BK, BM>());
        s_acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3) Causal + sliding mask + optional banded relative bias + exact FP32 online softmax
        // 4 SIMDs x 8 rows = 32 rows; each lane handles 2 KV cols (lane, lane + 32)
        for (uint r = sg; r < uint(BM); r += 4u) {
            bool q_valid = (tile_q0 + r) < total_q;
            uint qpos = tg_qpos[r];
            uint klo = tg_klo[r];
            uint ka = kb + lane;
            uint kb2 = kb + lane + 32u;
            bool va = q_valid && (lane < n_k) && (ka >= klo) && (ka <= qpos);
            bool vb = q_valid && (lane + 32u < n_k) && (kb2 >= klo) && (kb2 <= qpos);
            float sa = va ? sh.s[r * 64u + lane] : -INFINITY;
            float sb = vb ? sh.s[r * 64u + lane + 32u] : -INFINITY;
            if (p.d_rel > 0u && p.d_rel <= 16u) {
                uint rb_base = r * 16u;
                if (va) {
                    uint dist = qpos - ka;
                    if (dist < p.rel_extent) {
                        float rb = 0.0f;
                        if (p.d_rel == 16u) {
                            #pragma clang loop unroll(full)
                            for (uint rd = 0u; rd < 16u; ++rd) {
                                rb = fma(tg_rq[rb_base + rd], rel_proj[ulong(rd) * p.rel_extent + dist], rb);
                            }
                        } else {
                            for (uint rd = 0u; rd < p.d_rel; ++rd) {
                                rb = fma(tg_rq[rb_base + rd], rel_proj[ulong(rd) * p.rel_extent + dist], rb);
                            }
                        }
                        sa += rb;
                    }
                }
                if (vb) {
                    uint dist = qpos - kb2;
                    if (dist < p.rel_extent) {
                        float rb = 0.0f;
                        if (p.d_rel == 16u) {
                            #pragma clang loop unroll(full)
                            for (uint rd = 0u; rd < 16u; ++rd) {
                                rb = fma(tg_rq[rb_base + rd], rel_proj[ulong(rd) * p.rel_extent + dist], rb);
                            }
                        } else {
                            for (uint rd = 0u; rd < p.d_rel; ++rd) {
                                rb = fma(tg_rq[rb_base + rd], rel_proj[ulong(rd) * p.rel_extent + dist], rb);
                            }
                        }
                        sb += rb;
                    }
                }
            }
            float m_tile = simd_max(max(sa, sb));
            float m_old = tg_m[r];
            float m_new = max(m_old, m_tile);
            float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
            float pa = (va && isfinite(m_new)) ? exp(sa - m_new) : 0.0f;
            float pb = (vb && isfinite(m_new)) ? exp(sb - m_new) : 0.0f;
            float l_tile = simd_sum(pa + pb);
            tg_p[r * 64u + lane] = half(pa);
            tg_p[r * 64u + lane + 32u] = half(pb);
            if (lane == 0u) {
                tg_m[r] = m_new;
                tg_alpha[r] = alpha;
                tg_l[r] = tg_l[r] * alpha + l_tile;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4) Rescale O accumulators and run O += P @ V via hardware Metal 4.1 NAX
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                float al = tg_alpha[o_row[i]];
                o0[i] *= al;
                if (d_chunks > 1) o1[i] *= al;
            }
        }
        for (int dc = 0; dc < d_chunks; ++dc) {
            uint d4_off = uint(dc) * 16u;
            for (uint vi = tid; vi < 1024u; vi += 128u) {
                uint j = vi >> 4;
                uint c4 = vi & 15u;
                if (j < n_k) {
                    uint kp = kb + j;
                    uint slot = (p.sliding > 0u) ? (kp % p.kv_cap) : kp;
                    ulong voff4 = (ulong(slot) * p.nk + kh) * hd4 + d4_off + c4;
                    if (p.kv_int8 == 0u) {
                        kv_tg4[vi] = vh4[voff4];
                    } else {
                        half vs = v_scales[ulong(slot) * p.nk + kh];
                        kv_tg4[vi] = half4(vi4[voff4]) * vs;
                    }
                } else {
                    kv_tg4[vi] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (dc == 0) op_pv.run(tP, tKV, o0);
            else         op_pv.run(tP, tKV, o1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 5) Normalize by tg_l, fuse optional sigmoid output gate, write coalesced float4 to out
    device float4 *out4 = reinterpret_cast<device float4 *>(out);
    device const float4 *gate4 = reinterpret_cast<device const float4 *>(gate);
    auto tOut = tensor<threadgroup float, extents<int, BD, BM>, tensor_inline>(sh.s, extents<int, BD, BM>());
    threadgroup float4 *out_tg4 = reinterpret_cast<threadgroup float4 *>(sh.s);
    for (int dc = 0; dc < d_chunks; ++dc) {
        if (dc == 0) o0.store(tOut);
        else         o1.store(tOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint d4_off = uint(dc) * 16u;
        for (uint vi = tid; vi < 512u; vi += 128u) {
            uint r = vi >> 4;
            uint c4 = vi & 15u;
            uint qf = tile_q0 + r;
            if (qf < total_q) {
                uint tr = qf / gqa;
                uint hr = kh * gqa + (qf % gqa);
                ulong ooff4 = (ulong(tr) * p.nq + hr) * hd4 + d4_off + c4;
                float inv_l = (tg_l[r] > 0.0f) ? (1.0f / tg_l[r]) : 0.0f;
                float4 res = out_tg4[vi] * inv_l;
                if (p.has_gate != 0u) {
                    float4 g = gate4[ooff4];
                    res /= (float4(1.0f) + exp(-g));
                }
                out4[ooff4] = res;
            }
        }
        if (dc + 1 < d_chunks) threadgroup_barrier(mem_flags::mem_threadgroup);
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
