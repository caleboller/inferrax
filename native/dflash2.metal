// Native Metal kernels for DFlash2 speculative drafting.
// Included after linear.metal so bf16 helpers and layout conventions stay shared.

inline float dflash_bf16(ushort bits) {
#if __METAL_VERSION__ >= 310
    return float(as_type<bfloat>(bits));
#else
    return as_type<float>(uint(bits) << 16);
#endif
}

inline float4 dflash_bf16x4(ushort4 bits) {
#if __METAL_VERSION__ >= 310
    return float4(as_type<bfloat4>(bits));
#else
    return as_type<float4>(uint4(bits) << 16);
#endif
}

struct DFlashGemmShape {
    uint cols, rows, inputs, x_f16;
};

constant uint DFlashM [[function_constant(1)]];

// Multi-row BF16 matrix multiply: Y[M, N] = X[M, K] @ W[N, K]^T.
// Fast path: 1 SIMD group computes 2 output rows across M inputs simultaneously,
// issuing 2x unrolled coalesced loads (16 bytes/lane) to maximize DRAM MLP.
template <uint M>
inline void bf16_gemm_pair(device const float *x, device const ushort *w, device float *y,
                           uint cols, uint rows, uint row, uint lane) {
    device const ushort4 *w0 = reinterpret_cast<device const ushort4 *>(w + ulong(row) * cols);
    device const ushort4 *w1 = reinterpret_cast<device const ushort4 *>(w + ulong(row + 1) * cols);
    float acc0[M] = {};
    float acc1[M] = {};
    uint groups = cols / 4;
    uint g = lane;
    if constexpr (M <= 6) {
        for (; g + 32 < groups; g += 64) {
            ushort4 r0_0 = w0[g], r1_0 = w1[g];
            ushort4 r0_1 = w0[g + 32], r1_1 = w1[g + 32];
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                device const float4 *xm = reinterpret_cast<device const float4 *>(x + ulong(m) * cols);
                float4 xv0 = xm[g];
                acc0[m] += dot(dflash_bf16x4(r0_0), xv0);
                acc1[m] += dot(dflash_bf16x4(r1_0), xv0);
                float4 xv1 = xm[g + 32];
                acc0[m] += dot(dflash_bf16x4(r0_1), xv1);
                acc1[m] += dot(dflash_bf16x4(r1_1), xv1);
            }
        }
    }
    for (; g < groups; g += 32) {
        float4 a0 = dflash_bf16x4(w0[g]);
        float4 a1 = dflash_bf16x4(w1[g]);
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            float4 xv = reinterpret_cast<device const float4 *>(x + ulong(m) * cols)[g];
            acc0[m] += dot(a0, xv);
            acc1[m] += dot(a1, xv);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        float s0 = simd_sum(acc0[m]);
        float s1 = simd_sum(acc1[m]);
        if (lane == 0) {
            y[ulong(m) * rows + row] = s0;
            y[ulong(m) * rows + row + 1] = s1;
        }
    }
}

kernel void dflash_bf16_gemm(device const float *x [[buffer(0)]],
                             device const ushort *w [[buffer(1)]],
                             device float *y [[buffer(2)]],
                             constant DFlashGemmShape &s [[buffer(3)]],
                             uint3 pos [[thread_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint pair = pos.x / 32;
    uint row = pair * 2;
    if (row >= s.rows) return;
    if (s.cols % 4 == 0 && row + 1 < s.rows) {
        if (DFlashM == 8) bf16_gemm_pair<8>(x, w, y, s.cols, s.rows, row, lane);
        else if (DFlashM == 7) bf16_gemm_pair<7>(x, w, y, s.cols, s.rows, row, lane);
        else if (DFlashM == 6) bf16_gemm_pair<6>(x, w, y, s.cols, s.rows, row, lane);
        else if (DFlashM == 5) bf16_gemm_pair<5>(x, w, y, s.cols, s.rows, row, lane);
        else if (DFlashM == 4) bf16_gemm_pair<4>(x, w, y, s.cols, s.rows, row, lane);
        else if (DFlashM == 3) bf16_gemm_pair<3>(x, w, y, s.cols, s.rows, row, lane);
        else if (DFlashM == 2) bf16_gemm_pair<2>(x, w, y, s.cols, s.rows, row, lane);
        else bf16_gemm_pair<1>(x, w, y, s.cols, s.rows, row, lane);
        return;
    }
    // Generic fallback for odd row counts or small test dimensions.
    for (uint r = row; r < min(row + 2, s.rows); ++r) {
        device const ushort *wr = w + ulong(r) * s.cols;
        for (uint m = 0; m < s.inputs; ++m) {
            device const float *xm = x + ulong(m) * s.cols;
            float sum = 0.0f;
            for (uint c = lane; c < s.cols; c += 32) sum += dflash_bf16(wr[c]) * xm[c];
            float total = simd_sum(sum);
            if (lane == 0) y[ulong(m) * s.rows + r] = total;
        }
    }
}

// 4-SIMD-per-row parallel K-reduction for narrow BF16 DFlash2 projections
// (k_proj/v_proj 256x2048 -> 256 TGs instead of 32; attn/mlp kproj 512x2048 -> 512 TGs).
template <uint M>
inline void bf16_gemm_k4_impl(device const float *x, device const ushort *w, device float *y,
                              uint cols, uint rows, uint row, uint lane, uint sg,
                              threadgroup float (*partials)[8]) {
    uint groups = cols / 4;
    uint chunk = groups / 4;
    uint start = sg * chunk;
    uint end = start + chunk;
    device const ushort4 *w0 = reinterpret_cast<device const ushort4 *>(w + ulong(row) * cols);
    float acc[M] = {};
    uint g = start + lane;
    for (; g + 32 < end; g += 64) {
        ushort4 r0 = w0[g], r1 = w0[g + 32];
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            device const float4 *xm = reinterpret_cast<device const float4 *>(x + ulong(m) * cols);
            acc[m] += dot(dflash_bf16x4(r0), xm[g]);
            acc[m] += dot(dflash_bf16x4(r1), xm[g + 32]);
        }
    }
    for (; g < end; g += 32) {
        float4 a0 = dflash_bf16x4(w0[g]);
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            acc[m] += dot(a0, reinterpret_cast<device const float4 *>(x + ulong(m) * cols)[g]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        float v = simd_sum(acc[m]);
        if (lane == 0) partials[sg][m] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < M) {
        float total = (partials[0][lane] + partials[1][lane]) + (partials[2][lane] + partials[3][lane]);
        y[ulong(lane) * rows + row] = total;
    }
}

kernel void dflash_bf16_gemm_k4(device const float *x [[buffer(0)]],
                                device const ushort *w [[buffer(1)]],
                                device float *y [[buffer(2)]],
                                constant DFlashGemmShape &s [[buffer(3)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[4][8];
    if (row >= s.rows) return;
    if (DFlashM == 8) bf16_gemm_k4_impl<8>(x, w, y, s.cols, s.rows, row, lane, sg, partials);
    else if (DFlashM == 7) bf16_gemm_k4_impl<7>(x, w, y, s.cols, s.rows, row, lane, sg, partials);
    else if (DFlashM == 6) bf16_gemm_k4_impl<6>(x, w, y, s.cols, s.rows, row, lane, sg, partials);
    else if (DFlashM == 5) bf16_gemm_k4_impl<5>(x, w, y, s.cols, s.rows, row, lane, sg, partials);
    else if (DFlashM == 4) bf16_gemm_k4_impl<4>(x, w, y, s.cols, s.rows, row, lane, sg, partials);
    else if (DFlashM == 3) bf16_gemm_k4_impl<3>(x, w, y, s.cols, s.rows, row, lane, sg, partials);
    else if (DFlashM == 2) bf16_gemm_k4_impl<2>(x, w, y, s.cols, s.rows, row, lane, sg, partials);
    else bf16_gemm_k4_impl<1>(x, w, y, s.cols, s.rows, row, lane, sg, partials);
}

// Fused gate_proj + up_proj + SiLU(gate) * up for M <= 8 rows.
// Reads X[M, K] once per SIMD group with 2x unrolled weight loads for DRAM MLP.
template <uint M>
inline void bf16_swiglu_row(device const float *x, device const ushort *wg, device const ushort *wu,
                            device float *y, uint cols, uint rows, uint row, uint lane) {
    device const ushort4 *g0 = reinterpret_cast<device const ushort4 *>(wg + ulong(row) * cols);
    device const ushort4 *u0 = reinterpret_cast<device const ushort4 *>(wu + ulong(row) * cols);
    float ag[M] = {};
    float au[M] = {};
    uint groups = cols / 4;
    uint g = lane;
    if constexpr (M <= 6) {
        for (; g + 32 < groups; g += 64) {
            ushort4 rg0 = g0[g], ru0 = u0[g];
            ushort4 rg1 = g0[g + 32], ru1 = u0[g + 32];
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                device const float4 *xm = reinterpret_cast<device const float4 *>(x + ulong(m) * cols);
                float4 xv0 = xm[g];
                ag[m] += dot(dflash_bf16x4(rg0), xv0);
                au[m] += dot(dflash_bf16x4(ru0), xv0);
                float4 xv1 = xm[g + 32];
                ag[m] += dot(dflash_bf16x4(rg1), xv1);
                au[m] += dot(dflash_bf16x4(ru1), xv1);
            }
        }
    }
    for (; g < groups; g += 32) {
        float4 gv = dflash_bf16x4(g0[g]);
        float4 uv = dflash_bf16x4(u0[g]);
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            float4 xv = reinterpret_cast<device const float4 *>(x + ulong(m) * cols)[g];
            ag[m] += dot(gv, xv);
            au[m] += dot(uv, xv);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        float gval = simd_sum(ag[m]);
        float uval = simd_sum(au[m]);
        if (lane == 0) {
            y[ulong(m) * rows + row] = (gval * (1.0f / (1.0f + exp(-gval)))) * uval;
        }
    }
}

kernel void dflash_bf16_swiglu(device const float *x [[buffer(0)]],
                               device const ushort *wg [[buffer(1)]],
                               device const ushort *wu [[buffer(2)]],
                               device float *y [[buffer(3)]],
                               constant DFlashGemmShape &s [[buffer(4)]],
                               uint3 pos [[thread_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint row = pos.x / 32;
    if (row >= s.rows) return;
    if (s.cols % 4 == 0) {
        if (DFlashM == 8) bf16_swiglu_row<8>(x, wg, wu, y, s.cols, s.rows, row, lane);
        else if (DFlashM == 7) bf16_swiglu_row<7>(x, wg, wu, y, s.cols, s.rows, row, lane);
        else if (DFlashM == 6) bf16_swiglu_row<6>(x, wg, wu, y, s.cols, s.rows, row, lane);
        else if (DFlashM == 5) bf16_swiglu_row<5>(x, wg, wu, y, s.cols, s.rows, row, lane);
        else if (DFlashM == 4) bf16_swiglu_row<4>(x, wg, wu, y, s.cols, s.rows, row, lane);
        else if (DFlashM == 3) bf16_swiglu_row<3>(x, wg, wu, y, s.cols, s.rows, row, lane);
        else if (DFlashM == 2) bf16_swiglu_row<2>(x, wg, wu, y, s.cols, s.rows, row, lane);
        else bf16_swiglu_row<1>(x, wg, wu, y, s.cols, s.rows, row, lane);
        return;
    }
    device const ushort *gr = wg + ulong(row) * s.cols;
    device const ushort *ur = wu + ulong(row) * s.cols;
    for (uint m = 0; m < s.inputs; ++m) {
        device const float *xm = x + ulong(m) * s.cols;
        float sg_s = 0.0f, su = 0.0f;
        for (uint c = lane; c < s.cols; c += 32) {
            float xv = xm[c];
            sg_s += dflash_bf16(gr[c]) * xv;
            su += dflash_bf16(ur[c]) * xv;
        }
        float gval = simd_sum(sg_s), uval = simd_sum(su);
        if (lane == 0) y[ulong(m) * s.rows + row] = (gval * (1.0f / (1.0f + exp(-gval)))) * uval;
    }
}

// ============================================================================
// General group-64 8-bit affine GEMM / K4-GEMM / SwiGLU primitives.
// Layout per matrix [rows, cols] (cols % 128 == 0):
//   codes[rows, cols] uint8, scales[rows, cols/64] bf16, biases[rows, cols/64] bf16.
// Each 32-thread SIMD processes 128 contiguous cols per step (2 groups of 64:
// lanes 0..15 share group 2*g, lanes 16..31 share group 2*g+1) -> 128-byte coalesced
// cache-line reads at ~1.88x lower DRAM traffic than BF16.
// ============================================================================
template <uint M, bool XHalf = false>
inline void q8_gemm_pair(device const uchar *x_raw, device const uchar *codes,
                         device const ushort *scales, device const ushort *biases,
                         device float *y, uint cols, uint rows, uint row, uint lane) {
    device const uchar4 *w0 = reinterpret_cast<device const uchar4 *>(codes + ulong(row) * cols);
    device const uchar4 *w1 = reinterpret_cast<device const uchar4 *>(codes + ulong(row + 1) * cols);
    uint pstride = cols / 64;
    device const ushort *s0 = scales + ulong(row) * pstride;
    device const ushort *b0 = biases + ulong(row) * pstride;
    device const ushort *s1 = scales + ulong(row + 1) * pstride;
    device const ushort *b1 = biases + ulong(row + 1) * pstride;
    float acc0[M] = {};
    float acc1[M] = {};
    uint groups = cols / 4;
    uint hg = lane >> 4;
    uint g = lane, pg = hg;
    if constexpr (M <= 6) {
        for (; g + 32 < groups; g += 64, pg += 4) {
            uchar4 c0_0 = w0[g], c1_0 = w1[g];
            uchar4 c0_1 = w0[g + 32], c1_1 = w1[g + 32];
            half s00 = half(dflash_bf16(s0[pg])), b00 = half(dflash_bf16(b0[pg]));
            half s10 = half(dflash_bf16(s1[pg])), b10 = half(dflash_bf16(b1[pg]));
            half s01 = half(dflash_bf16(s0[pg + 2])), b01 = half(dflash_bf16(b0[pg + 2]));
            half s11 = half(dflash_bf16(s1[pg + 2])), b11 = half(dflash_bf16(b1[pg + 2]));
            half4 a0 = half4(c0_0) * s00 + b00;
            half4 a1 = half4(c1_0) * s10 + b10;
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                half4 xv0 = XHalf
                    ? reinterpret_cast<device const half4 *>(reinterpret_cast<device const half *>(x_raw) + ulong(m) * cols)[g]
                    : half4(reinterpret_cast<device const float4 *>(reinterpret_cast<device const float *>(x_raw) + ulong(m) * cols)[g]);
                acc0[m] += float(dot(a0, xv0));
                acc1[m] += float(dot(a1, xv0));
            }
            a0 = half4(c0_1) * s01 + b01;
            a1 = half4(c1_1) * s11 + b11;
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                half4 xv1 = XHalf
                    ? reinterpret_cast<device const half4 *>(reinterpret_cast<device const half *>(x_raw) + ulong(m) * cols)[g + 32]
                    : half4(reinterpret_cast<device const float4 *>(reinterpret_cast<device const float *>(x_raw) + ulong(m) * cols)[g + 32]);
                acc0[m] += float(dot(a0, xv1));
                acc1[m] += float(dot(a1, xv1));
            }
        }
    }
    for (; g < groups; g += 32, pg += 2) {
        half4 a0 = half4(w0[g]) * half(dflash_bf16(s0[pg])) + half(dflash_bf16(b0[pg]));
        half4 a1 = half4(w1[g]) * half(dflash_bf16(s1[pg])) + half(dflash_bf16(b1[pg]));
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            half4 xv = XHalf
                ? reinterpret_cast<device const half4 *>(reinterpret_cast<device const half *>(x_raw) + ulong(m) * cols)[g]
                : half4(reinterpret_cast<device const float4 *>(reinterpret_cast<device const float *>(x_raw) + ulong(m) * cols)[g]);
            acc0[m] += float(dot(a0, xv));
            acc1[m] += float(dot(a1, xv));
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        float v0 = simd_sum(acc0[m]);
        float v1 = simd_sum(acc1[m]);
        if (lane == 0) {
            y[ulong(m) * rows + row] = v0;
            y[ulong(m) * rows + row + 1] = v1;
        }
    }
}

kernel void dflash_q8_gemm(device const uchar *x [[buffer(0)]],
                           device const uchar *codes [[buffer(1)]],
                           device const ushort *scales [[buffer(2)]],
                           device const ushort *biases [[buffer(3)]],
                           device float *y [[buffer(4)]],
                           constant DFlashGemmShape &s [[buffer(5)]],
                           uint3 pos [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint row = (pos.x / 32) * 2;
    if (row >= s.rows) return;
    if (s.cols % 128 == 0 && row + 1 < s.rows) {
        if (s.x_f16) {
            if (DFlashM == 8) q8_gemm_pair<8, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else if (DFlashM == 7) q8_gemm_pair<7, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else if (DFlashM == 6) q8_gemm_pair<6, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else if (DFlashM == 5) q8_gemm_pair<5, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else if (DFlashM == 4) q8_gemm_pair<4, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else if (DFlashM == 3) q8_gemm_pair<3, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else if (DFlashM == 2) q8_gemm_pair<2, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else q8_gemm_pair<1, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
        } else {
            if (DFlashM == 8) q8_gemm_pair<8, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else if (DFlashM == 7) q8_gemm_pair<7, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else if (DFlashM == 6) q8_gemm_pair<6, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else if (DFlashM == 5) q8_gemm_pair<5, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else if (DFlashM == 4) q8_gemm_pair<4, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else if (DFlashM == 3) q8_gemm_pair<3, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else if (DFlashM == 2) q8_gemm_pair<2, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else q8_gemm_pair<1, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
        }
        return;
    }
    uint pstride = s.cols / 64;
    for (uint r = row; r < min(row + 2, s.rows); ++r) {
        device const uchar *wr = codes + ulong(r) * s.cols;
        device const ushort *sr = scales + ulong(r) * pstride;
        device const ushort *br = biases + ulong(r) * pstride;
        for (uint m = 0; m < s.inputs; ++m) {
            float sum = 0.0f;
            for (uint c = lane; c < s.cols; c += 32) {
                uint pg = c / 64;
                float xv = s.x_f16
                    ? float(reinterpret_cast<device const half *>(x)[ulong(m) * s.cols + c])
                    : reinterpret_cast<device const float *>(x)[ulong(m) * s.cols + c];
                sum += (float(wr[c]) * dflash_bf16(sr[pg]) + dflash_bf16(br[pg])) * xv;
            }
            float total = simd_sum(sum);
            if (lane == 0) y[ulong(m) * s.rows + r] = total;
        }
    }
}

template <uint M>
inline void q8_gemm_k4_impl(device const float *x, device const uchar *codes,
                            device const ushort *scales, device const ushort *biases,
                            device float *y, uint cols, uint rows, uint row, uint lane, uint sg,
                            threadgroup float (*partials)[8]) {
    uint groups = cols / 4;
    uint chunk = groups / 4;
    uint start = sg * chunk;
    uint end = start + chunk;
    uint pstride = cols / 64;
    device const uchar4 *w0 = reinterpret_cast<device const uchar4 *>(codes + ulong(row) * cols);
    device const ushort *s0 = scales + ulong(row) * pstride;
    device const ushort *b0 = biases + ulong(row) * pstride;
    float acc[M] = {};
    uint g = start + lane;
    uint pg = (start / 16) + (lane >> 4);
    for (; g + 32 < end; g += 64, pg += 4) {
        float4 a0 = float4(w0[g]) * dflash_bf16(s0[pg]) + dflash_bf16(b0[pg]);
        float4 a1 = float4(w0[g + 32]) * dflash_bf16(s0[pg + 2]) + dflash_bf16(b0[pg + 2]);
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            device const float4 *xm = reinterpret_cast<device const float4 *>(x + ulong(m) * cols);
            acc[m] += dot(a0, xm[g]);
            acc[m] += dot(a1, xm[g + 32]);
        }
    }
    for (; g < end; g += 32, pg += 2) {
        float4 a0 = float4(w0[g]) * dflash_bf16(s0[pg]) + dflash_bf16(b0[pg]);
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            acc[m] += dot(a0, reinterpret_cast<device const float4 *>(x + ulong(m) * cols)[g]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        float v = simd_sum(acc[m]);
        if (lane == 0) partials[sg][m] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < M) {
        float total = (partials[0][lane] + partials[1][lane]) + (partials[2][lane] + partials[3][lane]);
        y[ulong(lane) * rows + row] = total;
    }
}

kernel void dflash_q8_gemm_k4(device const float *x [[buffer(0)]],
                              device const uchar *codes [[buffer(1)]],
                              device const ushort *scales [[buffer(2)]],
                              device const ushort *biases [[buffer(3)]],
                              device float *y [[buffer(4)]],
                              constant DFlashGemmShape &s [[buffer(5)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[4][8];
    if (row >= s.rows) return;
    if (DFlashM == 8) q8_gemm_k4_impl<8>(x, codes, scales, biases, y, s.cols, s.rows, row, lane, sg, partials);
    else if (DFlashM == 7) q8_gemm_k4_impl<7>(x, codes, scales, biases, y, s.cols, s.rows, row, lane, sg, partials);
    else if (DFlashM == 6) q8_gemm_k4_impl<6>(x, codes, scales, biases, y, s.cols, s.rows, row, lane, sg, partials);
    else if (DFlashM == 5) q8_gemm_k4_impl<5>(x, codes, scales, biases, y, s.cols, s.rows, row, lane, sg, partials);
    else if (DFlashM == 4) q8_gemm_k4_impl<4>(x, codes, scales, biases, y, s.cols, s.rows, row, lane, sg, partials);
    else if (DFlashM == 3) q8_gemm_k4_impl<3>(x, codes, scales, biases, y, s.cols, s.rows, row, lane, sg, partials);
    else if (DFlashM == 2) q8_gemm_k4_impl<2>(x, codes, scales, biases, y, s.cols, s.rows, row, lane, sg, partials);
    else q8_gemm_k4_impl<1>(x, codes, scales, biases, y, s.cols, s.rows, row, lane, sg, partials);
}

// 2-rows-per-SIMD Q8 SwiGLU reading half4 x and writing half y:
// cuts L1/L2 x-read bandwidth 4x (2x from R=2, 2x from half vs float).
template <uint M>
inline void q8_swiglu_pair(device const half *x,
                           device const uchar *wg, device const ushort *sg_p, device const ushort *bg_p,
                           device const uchar *wu, device const ushort *su_p, device const ushort *bu_p,
                           device half *y, uint cols, uint rows, uint row, uint lane) {
    device const uchar4 *g0 = reinterpret_cast<device const uchar4 *>(wg + ulong(row) * cols);
    device const uchar4 *u0 = reinterpret_cast<device const uchar4 *>(wu + ulong(row) * cols);
    device const uchar4 *g1 = reinterpret_cast<device const uchar4 *>(wg + ulong(row + 1) * cols);
    device const uchar4 *u1 = reinterpret_cast<device const uchar4 *>(wu + ulong(row + 1) * cols);
    uint pstride = cols / 64;
    device const ushort *gs0 = sg_p + ulong(row) * pstride, *gb0 = bg_p + ulong(row) * pstride;
    device const ushort *us0 = su_p + ulong(row) * pstride, *ub0 = bu_p + ulong(row) * pstride;
    device const ushort *gs1 = sg_p + ulong(row + 1) * pstride, *gb1 = bg_p + ulong(row + 1) * pstride;
    device const ushort *us1 = su_p + ulong(row + 1) * pstride, *ub1 = bu_p + ulong(row + 1) * pstride;
    float ag0[M] = {}, au0[M] = {}, ag1[M] = {}, au1[M] = {};
    uint groups = cols / 4;
    uint g = lane, pg = lane >> 4;
    for (; g < groups; g += 32, pg += 2) {
        uchar4 cg0 = g0[g], cu0 = u0[g], cg1 = g1[g], cu1 = u1[g];
        half4 vg0 = half4(cg0) * half(dflash_bf16(gs0[pg])) + half(dflash_bf16(gb0[pg]));
        half4 vu0 = half4(cu0) * half(dflash_bf16(us0[pg])) + half(dflash_bf16(ub0[pg]));
        half4 vg1 = half4(cg1) * half(dflash_bf16(gs1[pg])) + half(dflash_bf16(gb1[pg]));
        half4 vu1 = half4(cu1) * half(dflash_bf16(us1[pg])) + half(dflash_bf16(ub1[pg]));
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            half4 xv = reinterpret_cast<device const half4 *>(x + ulong(m) * cols)[g];
            ag0[m] += float(dot(vg0, xv));
            au0[m] += float(dot(vu0, xv));
            ag1[m] += float(dot(vg1, xv));
            au1[m] += float(dot(vu1, xv));
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        float gv0 = simd_sum(ag0[m]), uv0 = simd_sum(au0[m]);
        float gv1 = simd_sum(ag1[m]), uv1 = simd_sum(au1[m]);
        if (lane == 0) {
            y[ulong(m) * rows + row] = half((gv0 * (1.0f / (1.0f + exp(-gv0)))) * uv0);
            y[ulong(m) * rows + row + 1] = half((gv1 * (1.0f / (1.0f + exp(-gv1)))) * uv1);
        }
    }
}

kernel void dflash_q8_swiglu(device const half *x [[buffer(0)]],
                             device const uchar *wg [[buffer(1)]],
                             device const ushort *sg_p [[buffer(2)]],
                             device const ushort *bg_p [[buffer(3)]],
                             device const uchar *wu [[buffer(4)]],
                             device const ushort *su_p [[buffer(5)]],
                             device const ushort *bu_p [[buffer(6)]],
                             device half *y [[buffer(7)]],
                             constant DFlashGemmShape &s [[buffer(8)]],
                             uint3 pos [[thread_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint row = (pos.x / 32) * 2;
    if (row + 1 >= s.rows) return;
    if (DFlashM == 8) q8_swiglu_pair<8>(x, wg, sg_p, bg_p, wu, su_p, bu_p, y, s.cols, s.rows, row, lane);
    else if (DFlashM == 7) q8_swiglu_pair<7>(x, wg, sg_p, bg_p, wu, su_p, bu_p, y, s.cols, s.rows, row, lane);
    else if (DFlashM == 6) q8_swiglu_pair<6>(x, wg, sg_p, bg_p, wu, su_p, bu_p, y, s.cols, s.rows, row, lane);
    else if (DFlashM == 5) q8_swiglu_pair<5>(x, wg, sg_p, bg_p, wu, su_p, bu_p, y, s.cols, s.rows, row, lane);
    else if (DFlashM == 4) q8_swiglu_pair<4>(x, wg, sg_p, bg_p, wu, su_p, bu_p, y, s.cols, s.rows, row, lane);
    else if (DFlashM == 3) q8_swiglu_pair<3>(x, wg, sg_p, bg_p, wu, su_p, bu_p, y, s.cols, s.rows, row, lane);
    else if (DFlashM == 2) q8_swiglu_pair<2>(x, wg, sg_p, bg_p, wu, su_p, bu_p, y, s.cols, s.rows, row, lane);
    else q8_swiglu_pair<1>(x, wg, sg_p, bg_p, wu, su_p, bu_p, y, s.cols, s.rows, row, lane);
}

// Model-agnostic fused multi-projection primitives for packed BF16 / Q8 weight blobs
// sharing a single input x (e.g., q+k+v per layer or multi-layer context k+v).
struct DFlashMultiTarget {
    uint w_off, sc_off, bi_off, out_off, rows, row_prefix;
};

struct DFlashMultiShape {
    uint cols, count, inputs, total_rows, x_f16;
    DFlashMultiTarget targets[12];
};

template <uint M>
inline void dflash_bf16_multi_run(device const float *x, device const uchar *weights,
                                  device float *scratch, constant DFlashMultiShape &s,
                                  uint row, uint lane) {
    uint t = 0;
    for (uint i = 1; i < s.count; ++i) {
        if (row >= s.targets[i].row_prefix) t = i;
    }
    DFlashMultiTarget tgt = s.targets[t];
    uint local_row = row - tgt.row_prefix;
    device const ushort *w = reinterpret_cast<device const ushort *>(weights + tgt.w_off);
    device float *y = scratch + tgt.out_off;
    bf16_gemm_pair<M>(x, w, y, s.cols, tgt.rows, local_row, lane);
}

kernel void dflash_bf16_multi(device const float *x [[buffer(0)]],
                              device const uchar *weights [[buffer(1)]],
                              device float *scratch [[buffer(2)]],
                              constant DFlashMultiShape &s [[buffer(3)]],
                              uint3 pos [[thread_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint row = (pos.x / 32) * 2;
    if (row >= s.total_rows) return;
    if (DFlashM == 8) dflash_bf16_multi_run<8>(x, weights, scratch, s, row, lane);
    else if (DFlashM == 7) dflash_bf16_multi_run<7>(x, weights, scratch, s, row, lane);
    else if (DFlashM == 6) dflash_bf16_multi_run<6>(x, weights, scratch, s, row, lane);
    else if (DFlashM == 5) dflash_bf16_multi_run<5>(x, weights, scratch, s, row, lane);
    else if (DFlashM == 4) dflash_bf16_multi_run<4>(x, weights, scratch, s, row, lane);
    else if (DFlashM == 3) dflash_bf16_multi_run<3>(x, weights, scratch, s, row, lane);
    else if (DFlashM == 2) dflash_bf16_multi_run<2>(x, weights, scratch, s, row, lane);
    else dflash_bf16_multi_run<1>(x, weights, scratch, s, row, lane);
}

template <uint M>
inline void dflash_q8_multi_run(device const uchar *x, device const uchar *weights,
                                device float *scratch, constant DFlashMultiShape &s,
                                uint row, uint lane) {
    uint t = 0;
    for (uint i = 1; i < s.count; ++i) {
        if (row >= s.targets[i].row_prefix) t = i;
    }
    DFlashMultiTarget tgt = s.targets[t];
    uint local_row = row - tgt.row_prefix;
    device const uchar *codes = weights + tgt.w_off;
    device const ushort *scales = reinterpret_cast<device const ushort *>(weights + tgt.sc_off);
    device const ushort *biases = reinterpret_cast<device const ushort *>(weights + tgt.bi_off);
    device float *y = scratch + tgt.out_off;
    if (s.x_f16) q8_gemm_pair<M, true>(x, codes, scales, biases, y, s.cols, tgt.rows, local_row, lane);
    else q8_gemm_pair<M, false>(x, codes, scales, biases, y, s.cols, tgt.rows, local_row, lane);
}

kernel void dflash_q8_multi(device const uchar *x [[buffer(0)]],
                            device const uchar *weights [[buffer(1)]],
                            device float *scratch [[buffer(2)]],
                            constant DFlashMultiShape &s [[buffer(3)]],
                            uint3 pos [[thread_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint row = (pos.x / 32) * 2;
    if (row >= s.total_rows) return;
    if (DFlashM == 8) dflash_q8_multi_run<8>(x, weights, scratch, s, row, lane);
    else if (DFlashM == 7) dflash_q8_multi_run<7>(x, weights, scratch, s, row, lane);
    else if (DFlashM == 6) dflash_q8_multi_run<6>(x, weights, scratch, s, row, lane);
    else if (DFlashM == 5) dflash_q8_multi_run<5>(x, weights, scratch, s, row, lane);
    else if (DFlashM == 4) dflash_q8_multi_run<4>(x, weights, scratch, s, row, lane);
    else if (DFlashM == 3) dflash_q8_multi_run<3>(x, weights, scratch, s, row, lane);
    else if (DFlashM == 2) dflash_q8_multi_run<2>(x, weights, scratch, s, row, lane);
    else dflash_q8_multi_run<1>(x, weights, scratch, s, row, lane);
}

// ============================================================================
// General group-64 4-bit affine GEMM / K4-GEMM / SwiGLU / Multi primitives.
// Layout per matrix [rows, cols] (cols % 256 == 0):
//   codes[rows, cols/2] uint8 (lo nibble = even col, hi nibble = odd col),
//   scales[rows, cols/64] bf16, biases[rows, cols/64] bf16.
// ============================================================================
template <uint M, bool XHalf = false>
inline void q4_gemm_pair(device const uchar *x_raw, device const uchar *codes,
                         device const ushort *scales, device const ushort *biases,
                         device float *y, uint cols, uint rows, uint row, uint lane) {
    device const uint *w0 = reinterpret_cast<device const uint *>(codes + ulong(row) * (cols / 2));
    device const uint *w1 = reinterpret_cast<device const uint *>(codes + ulong(row + 1) * (cols / 2));
    uint pstride = cols / 64;
    device const ushort *s0 = scales + ulong(row) * pstride;
    device const ushort *b0 = biases + ulong(row) * pstride;
    device const ushort *s1 = scales + ulong(row + 1) * pstride;
    device const ushort *b1 = biases + ulong(row + 1) * pstride;
    half acc0[M] = {};
    half acc1[M] = {};
    uint groups8 = cols / 8;
    uint g = lane, pg = lane >> 3;
    if constexpr (M <= 8) {
        for (; g + 32 < groups8; g += 64, pg += 8) {
            uint pk0_0 = w0[g], pk1_0 = w1[g];
            uint pk0_1 = w0[g + 32], pk1_1 = w1[g + 32];
            half sc0 = half(dflash_bf16(s0[pg])), bi0 = half(dflash_bf16(b0[pg]));
            half sc1 = half(dflash_bf16(s1[pg])), bi1 = half(dflash_bf16(b1[pg]));
            half4 a0_lo = half4(pk0_0 & 15u, (pk0_0 >> 4) & 15u, (pk0_0 >> 8) & 15u, (pk0_0 >> 12) & 15u) * sc0 + bi0;
            half4 a0_hi = half4((pk0_0 >> 16) & 15u, (pk0_0 >> 20) & 15u, (pk0_0 >> 24) & 15u, (pk0_0 >> 28) & 15u) * sc0 + bi0;
            half4 a1_lo = half4(pk1_0 & 15u, (pk1_0 >> 4) & 15u, (pk1_0 >> 8) & 15u, (pk1_0 >> 12) & 15u) * sc1 + bi1;
            half4 a1_hi = half4((pk1_0 >> 16) & 15u, (pk1_0 >> 20) & 15u, (pk1_0 >> 24) & 15u, (pk1_0 >> 28) & 15u) * sc1 + bi1;
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                half4 xlo, xhi;
                if constexpr (XHalf) {
                    device const half4 *xm = reinterpret_cast<device const half4 *>(reinterpret_cast<device const half *>(x_raw) + ulong(m) * cols);
                    xlo = xm[2 * g]; xhi = xm[2 * g + 1];
                } else {
                    device const float4 *xm = reinterpret_cast<device const float4 *>(reinterpret_cast<device const float *>(x_raw) + ulong(m) * cols);
                    xlo = half4(xm[2 * g]); xhi = half4(xm[2 * g + 1]);
                }
                acc0[m] += dot(a0_lo, xlo) + dot(a0_hi, xhi);
                acc1[m] += dot(a1_lo, xlo) + dot(a1_hi, xhi);
            }
            sc0 = half(dflash_bf16(s0[pg + 4])); bi0 = half(dflash_bf16(b0[pg + 4]));
            sc1 = half(dflash_bf16(s1[pg + 4])); bi1 = half(dflash_bf16(b1[pg + 4]));
            a0_lo = half4(pk0_1 & 15u, (pk0_1 >> 4) & 15u, (pk0_1 >> 8) & 15u, (pk0_1 >> 12) & 15u) * sc0 + bi0;
            a0_hi = half4((pk0_1 >> 16) & 15u, (pk0_1 >> 20) & 15u, (pk0_1 >> 24) & 15u, (pk0_1 >> 28) & 15u) * sc0 + bi0;
            a1_lo = half4(pk1_1 & 15u, (pk1_1 >> 4) & 15u, (pk1_1 >> 8) & 15u, (pk1_1 >> 12) & 15u) * sc1 + bi1;
            a1_hi = half4((pk1_1 >> 16) & 15u, (pk1_1 >> 20) & 15u, (pk1_1 >> 24) & 15u, (pk1_1 >> 28) & 15u) * sc1 + bi1;
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                half4 xlo, xhi;
                if constexpr (XHalf) {
                    device const half4 *xm = reinterpret_cast<device const half4 *>(reinterpret_cast<device const half *>(x_raw) + ulong(m) * cols);
                    xlo = xm[2 * (g + 32)]; xhi = xm[2 * (g + 32) + 1];
                } else {
                    device const float4 *xm = reinterpret_cast<device const float4 *>(reinterpret_cast<device const float *>(x_raw) + ulong(m) * cols);
                    xlo = half4(xm[2 * (g + 32)]); xhi = half4(xm[2 * (g + 32) + 1]);
                }
                acc0[m] += dot(a0_lo, xlo) + dot(a0_hi, xhi);
                acc1[m] += dot(a1_lo, xlo) + dot(a1_hi, xhi);
            }
        }
    }
    for (; g < groups8; g += 32, pg += 4) {
        uint pk0 = w0[g], pk1 = w1[g];
        half sc0 = half(dflash_bf16(s0[pg])), bi0 = half(dflash_bf16(b0[pg]));
        half sc1 = half(dflash_bf16(s1[pg])), bi1 = half(dflash_bf16(b1[pg]));
        half4 a0_lo = half4(pk0 & 15u, (pk0 >> 4) & 15u, (pk0 >> 8) & 15u, (pk0 >> 12) & 15u) * sc0 + bi0;
        half4 a0_hi = half4((pk0 >> 16) & 15u, (pk0 >> 20) & 15u, (pk0 >> 24) & 15u, (pk0 >> 28) & 15u) * sc0 + bi0;
        half4 a1_lo = half4(pk1 & 15u, (pk1 >> 4) & 15u, (pk1 >> 8) & 15u, (pk1 >> 12) & 15u) * sc1 + bi1;
        half4 a1_hi = half4((pk1 >> 16) & 15u, (pk1 >> 20) & 15u, (pk1 >> 24) & 15u, (pk1 >> 28) & 15u) * sc1 + bi1;
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            half4 xlo, xhi;
            if constexpr (XHalf) {
                device const half4 *xm = reinterpret_cast<device const half4 *>(reinterpret_cast<device const half *>(x_raw) + ulong(m) * cols);
                xlo = xm[2 * g]; xhi = xm[2 * g + 1];
            } else {
                device const float4 *xm = reinterpret_cast<device const float4 *>(reinterpret_cast<device const float *>(x_raw) + ulong(m) * cols);
                xlo = half4(xm[2 * g]); xhi = half4(xm[2 * g + 1]);
            }
            acc0[m] += dot(a0_lo, xlo) + dot(a0_hi, xhi);
            acc1[m] += dot(a1_lo, xlo) + dot(a1_hi, xhi);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        float v0 = simd_sum(float(acc0[m]));
        float v1 = simd_sum(float(acc1[m]));
        if (lane == 0) {
            y[ulong(m) * rows + row] = v0;
            y[ulong(m) * rows + row + 1] = v1;
        }
    }
}

kernel void dflash_q4_gemm(device const uchar *x [[buffer(0)]],
                           device const uchar *codes [[buffer(1)]],
                           device const ushort *scales [[buffer(2)]],
                           device const ushort *biases [[buffer(3)]],
                           device float *y [[buffer(4)]],
                           constant DFlashGemmShape &s [[buffer(5)]],
                           uint3 pos [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint row = (pos.x / 32) * 2;
    if (row >= s.rows) return;
    if (s.cols % 256 == 0 && row + 1 < s.rows) {
        if (s.x_f16) {
            if (DFlashM == 8) q4_gemm_pair<8, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else if (DFlashM == 7) q4_gemm_pair<7, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else if (DFlashM == 6) q4_gemm_pair<6, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else if (DFlashM == 5) q4_gemm_pair<5, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else if (DFlashM == 4) q4_gemm_pair<4, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else if (DFlashM == 3) q4_gemm_pair<3, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else if (DFlashM == 2) q4_gemm_pair<2, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else q4_gemm_pair<1, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
        } else {
            if (DFlashM == 8) q4_gemm_pair<8, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else if (DFlashM == 7) q4_gemm_pair<7, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else if (DFlashM == 6) q4_gemm_pair<6, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else if (DFlashM == 5) q4_gemm_pair<5, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else if (DFlashM == 4) q4_gemm_pair<4, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else if (DFlashM == 3) q4_gemm_pair<3, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else if (DFlashM == 2) q4_gemm_pair<2, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
            else q4_gemm_pair<1, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
        }
        return;
    }
    uint pstride = s.cols / 64;
    for (uint r = row; r < min(row + 2, s.rows); ++r) {
        device const uchar *wr = codes + ulong(r) * (s.cols / 2);
        device const ushort *sr = scales + ulong(r) * pstride;
        device const ushort *br = biases + ulong(r) * pstride;
        for (uint m = 0; m < s.inputs; ++m) {
            float sum = 0.0f;
            for (uint c = lane; c < s.cols; c += 32) {
                uint pg = c / 64;
                uchar b = wr[c >> 1];
                uint q = (c & 1u) ? (b >> 4) : (b & 15u);
                float xv = s.x_f16
                    ? float(reinterpret_cast<device const half *>(x)[ulong(m) * s.cols + c])
                    : reinterpret_cast<device const float *>(x)[ulong(m) * s.cols + c];
                sum += (float(q) * dflash_bf16(sr[pg]) + dflash_bf16(br[pg])) * xv;
            }
            float total = simd_sum(sum);
            if (lane == 0) y[ulong(m) * s.rows + r] = total;
        }
    }
}

// Low-register 4-rows-per-SIMD Q4 GEMM with FP16 or FP32 inputs and compact
// half accumulators: halves L2 activation traffic on wide/medium matrices
// (fc 2048x10240, down 2048x6144, o_proj 2048x2048) with zero register spills.
template <uint M, bool XHalf = false>
inline void q4_gemm_quad(device const uchar *x_raw, device const uchar *codes,
                         device const ushort *scales, device const ushort *biases,
                         device float *y, uint cols, uint rows, uint row, uint lane) {
    ulong ws = cols / 8;
    ulong ps = cols / 64;
    device const uint *w = reinterpret_cast<device const uint *>(codes) + ulong(row) * ws;
    device const ushort *sc = scales + ulong(row) * ps;
    device const ushort *bi = biases + ulong(row) * ps;
    half acc0[M] = {}, acc1[M] = {}, acc2[M] = {}, acc3[M] = {};
    uint groups8 = cols / 8;
    uint g = lane, pg = lane >> 3;
    for (; g < groups8; g += 32, pg += 4) {
        uint p0 = w[g], p1 = w[ws + g], p2 = w[2u * ws + g], p3 = w[3u * ws + g];
        half s0 = half(dflash_bf16(sc[pg])), b0 = half(dflash_bf16(bi[pg]));
        half s1 = half(dflash_bf16(sc[ps + pg])), b1 = half(dflash_bf16(bi[ps + pg]));
        half s2 = half(dflash_bf16(sc[2u * ps + pg])), b2 = half(dflash_bf16(bi[2u * ps + pg]));
        half s3 = half(dflash_bf16(sc[3u * ps + pg])), b3 = half(dflash_bf16(bi[3u * ps + pg]));
        {
            half4 xlo[M];
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                if constexpr (XHalf) {
                    xlo[m] = reinterpret_cast<device const half4 *>(reinterpret_cast<device const half *>(x_raw) + ulong(m) * cols)[2u * g];
                } else {
                    xlo[m] = half4(reinterpret_cast<device const float4 *>(reinterpret_cast<device const float *>(x_raw) + ulong(m) * cols)[2u * g]);
                }
            }
            half4 a0 = half4(p0 & 15u, (p0 >> 4) & 15u, (p0 >> 8) & 15u, (p0 >> 12) & 15u) * s0 + b0;
            half4 a1 = half4(p1 & 15u, (p1 >> 4) & 15u, (p1 >> 8) & 15u, (p1 >> 12) & 15u) * s1 + b1;
            half4 a2 = half4(p2 & 15u, (p2 >> 4) & 15u, (p2 >> 8) & 15u, (p2 >> 12) & 15u) * s2 + b2;
            half4 a3 = half4(p3 & 15u, (p3 >> 4) & 15u, (p3 >> 8) & 15u, (p3 >> 12) & 15u) * s3 + b3;
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                acc0[m] += dot(a0, xlo[m]);
                acc1[m] += dot(a1, xlo[m]);
                acc2[m] += dot(a2, xlo[m]);
                acc3[m] += dot(a3, xlo[m]);
            }
        }
        {
            half4 xhi[M];
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                if constexpr (XHalf) {
                    xhi[m] = reinterpret_cast<device const half4 *>(reinterpret_cast<device const half *>(x_raw) + ulong(m) * cols)[2u * g + 1u];
                } else {
                    xhi[m] = half4(reinterpret_cast<device const float4 *>(reinterpret_cast<device const float *>(x_raw) + ulong(m) * cols)[2u * g + 1u]);
                }
            }
            half4 a0 = half4((p0 >> 16) & 15u, (p0 >> 20) & 15u, (p0 >> 24) & 15u, (p0 >> 28) & 15u) * s0 + b0;
            half4 a1 = half4((p1 >> 16) & 15u, (p1 >> 20) & 15u, (p1 >> 24) & 15u, (p1 >> 28) & 15u) * s1 + b1;
            half4 a2 = half4((p2 >> 16) & 15u, (p2 >> 20) & 15u, (p2 >> 24) & 15u, (p2 >> 28) & 15u) * s2 + b2;
            half4 a3 = half4((p3 >> 16) & 15u, (p3 >> 20) & 15u, (p3 >> 24) & 15u, (p3 >> 28) & 15u) * s3 + b3;
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                acc0[m] += dot(a0, xhi[m]);
                acc1[m] += dot(a1, xhi[m]);
                acc2[m] += dot(a2, xhi[m]);
                acc3[m] += dot(a3, xhi[m]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        float v0 = simd_sum(float(acc0[m]));
        float v1 = simd_sum(float(acc1[m]));
        float v2 = simd_sum(float(acc2[m]));
        float v3 = simd_sum(float(acc3[m]));
        if (lane == 0) {
            device float *ym = y + ulong(m) * rows + row;
            ym[0] = v0; ym[1] = v1; ym[2] = v2; ym[3] = v3;
        }
    }
}

kernel void dflash_q4_gemm_quad(device const uchar *x [[buffer(0)]],
                                device const uchar *codes [[buffer(1)]],
                                device const ushort *scales [[buffer(2)]],
                                device const ushort *biases [[buffer(3)]],
                                device float *y [[buffer(4)]],
                                constant DFlashGemmShape &s [[buffer(5)]],
                                uint3 pos [[thread_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint row = (pos.x / 32) * 4;
    if (row + 3 >= s.rows) return;
    if (s.x_f16) {
        if (DFlashM == 8) q4_gemm_quad<8, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
        else if (DFlashM == 7) q4_gemm_quad<7, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
        else if (DFlashM == 6) q4_gemm_quad<6, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
        else if (DFlashM == 5) q4_gemm_quad<5, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
        else if (DFlashM == 4) q4_gemm_quad<4, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
        else if (DFlashM == 3) q4_gemm_quad<3, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
        else if (DFlashM == 2) q4_gemm_quad<2, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
        else q4_gemm_quad<1, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
    } else {
        if (DFlashM == 8) q4_gemm_quad<8, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
        else if (DFlashM == 7) q4_gemm_quad<7, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
        else if (DFlashM == 6) q4_gemm_quad<6, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
        else if (DFlashM == 5) q4_gemm_quad<5, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
        else if (DFlashM == 4) q4_gemm_quad<4, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
        else if (DFlashM == 3) q4_gemm_quad<3, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
        else if (DFlashM == 2) q4_gemm_quad<2, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
        else q4_gemm_quad<1, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane);
    }
}

// 4-SIMD-per-row parallel K-reduction Q4 GEMM supporting both FP16 and FP32
// inputs with 2x unrolled weight loads and compact half accumulators. Scales
// active SIMDs 4x on narrow and wide-K projections (fc, down, o_proj, kproj).
template <uint M, bool XHalf = false>
inline void q4_gemm_k4_impl(device const uchar *x_raw, device const uchar *codes,
                            device const ushort *scales, device const ushort *biases,
                            device float *y, uint cols, uint rows, uint row, uint lane, uint sg,
                            threadgroup float (*partials)[8]) {
    uint groups8 = cols / 8;
    uint chunk = groups8 / 4;
    uint start = sg * chunk;
    uint end = start + chunk;
    uint pstride = cols / 64;
    device const uint *w0 = reinterpret_cast<device const uint *>(codes + ulong(row) * (cols / 2));
    device const ushort *s0 = scales + ulong(row) * pstride;
    device const ushort *b0 = biases + ulong(row) * pstride;
    half acc[M] = {};
    uint g = start + lane;
    uint pg = (start >> 3) + (lane >> 3);
    for (; g + 32 < end; g += 64, pg += 8) {
        uint pk0 = w0[g], pk1 = w0[g + 32];
        half sc0 = half(dflash_bf16(s0[pg])), bi0 = half(dflash_bf16(b0[pg]));
        half4 alo = half4(pk0 & 15u, (pk0 >> 4) & 15u, (pk0 >> 8) & 15u, (pk0 >> 12) & 15u) * sc0 + bi0;
        half4 ahi = half4((pk0 >> 16) & 15u, (pk0 >> 20) & 15u, (pk0 >> 24) & 15u, (pk0 >> 28) & 15u) * sc0 + bi0;
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            half4 xlo, xhi;
            if constexpr (XHalf) {
                device const half4 *xm = reinterpret_cast<device const half4 *>(reinterpret_cast<device const half *>(x_raw) + ulong(m) * cols);
                xlo = xm[2 * g]; xhi = xm[2 * g + 1];
            } else {
                device const float4 *xm = reinterpret_cast<device const float4 *>(reinterpret_cast<device const float *>(x_raw) + ulong(m) * cols);
                xlo = half4(xm[2 * g]); xhi = half4(xm[2 * g + 1]);
            }
            acc[m] += dot(alo, xlo) + dot(ahi, xhi);
        }
        half sc1 = half(dflash_bf16(s0[pg + 4])), bi1 = half(dflash_bf16(b0[pg + 4]));
        alo = half4(pk1 & 15u, (pk1 >> 4) & 15u, (pk1 >> 8) & 15u, (pk1 >> 12) & 15u) * sc1 + bi1;
        ahi = half4((pk1 >> 16) & 15u, (pk1 >> 20) & 15u, (pk1 >> 24) & 15u, (pk1 >> 28) & 15u) * sc1 + bi1;
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            half4 xlo, xhi;
            if constexpr (XHalf) {
                device const half4 *xm = reinterpret_cast<device const half4 *>(reinterpret_cast<device const half *>(x_raw) + ulong(m) * cols);
                xlo = xm[2 * (g + 32)]; xhi = xm[2 * (g + 32) + 1];
            } else {
                device const float4 *xm = reinterpret_cast<device const float4 *>(reinterpret_cast<device const float *>(x_raw) + ulong(m) * cols);
                xlo = half4(xm[2 * (g + 32)]); xhi = half4(xm[2 * (g + 32) + 1]);
            }
            acc[m] += dot(alo, xlo) + dot(ahi, xhi);
        }
    }
    for (; g < end; g += 32, pg += 4) {
        uint pk = w0[g];
        half sc = half(dflash_bf16(s0[pg])), bi = half(dflash_bf16(b0[pg]));
        half4 alo = half4(pk & 15u, (pk >> 4) & 15u, (pk >> 8) & 15u, (pk >> 12) & 15u) * sc + bi;
        half4 ahi = half4((pk >> 16) & 15u, (pk >> 20) & 15u, (pk >> 24) & 15u, (pk >> 28) & 15u) * sc + bi;
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            half4 xlo, xhi;
            if constexpr (XHalf) {
                device const half4 *xm = reinterpret_cast<device const half4 *>(reinterpret_cast<device const half *>(x_raw) + ulong(m) * cols);
                xlo = xm[2 * g]; xhi = xm[2 * g + 1];
            } else {
                device const float4 *xm = reinterpret_cast<device const float4 *>(reinterpret_cast<device const float *>(x_raw) + ulong(m) * cols);
                xlo = half4(xm[2 * g]); xhi = half4(xm[2 * g + 1]);
            }
            acc[m] += dot(alo, xlo) + dot(ahi, xhi);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        float v = simd_sum(float(acc[m]));
        if (lane == 0) partials[sg][m] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < M) {
        float total = (partials[0][lane] + partials[1][lane]) + (partials[2][lane] + partials[3][lane]);
        y[ulong(lane) * rows + row] = total;
    }
}

kernel void dflash_q4_gemm_k4(device const uchar *x [[buffer(0)]],
                              device const uchar *codes [[buffer(1)]],
                              device const ushort *scales [[buffer(2)]],
                              device const ushort *biases [[buffer(3)]],
                              device float *y [[buffer(4)]],
                              constant DFlashGemmShape &s [[buffer(5)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[4][8];
    if (row >= s.rows) return;
    if (s.x_f16) {
        if (DFlashM == 8) q4_gemm_k4_impl<8, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane, sg, partials);
        else if (DFlashM == 7) q4_gemm_k4_impl<7, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane, sg, partials);
        else if (DFlashM == 6) q4_gemm_k4_impl<6, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane, sg, partials);
        else if (DFlashM == 5) q4_gemm_k4_impl<5, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane, sg, partials);
        else if (DFlashM == 4) q4_gemm_k4_impl<4, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane, sg, partials);
        else if (DFlashM == 3) q4_gemm_k4_impl<3, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane, sg, partials);
        else if (DFlashM == 2) q4_gemm_k4_impl<2, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane, sg, partials);
        else q4_gemm_k4_impl<1, true>(x, codes, scales, biases, y, s.cols, s.rows, row, lane, sg, partials);
    } else {
        if (DFlashM == 8) q4_gemm_k4_impl<8, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane, sg, partials);
        else if (DFlashM == 7) q4_gemm_k4_impl<7, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane, sg, partials);
        else if (DFlashM == 6) q4_gemm_k4_impl<6, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane, sg, partials);
        else if (DFlashM == 5) q4_gemm_k4_impl<5, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane, sg, partials);
        else if (DFlashM == 4) q4_gemm_k4_impl<4, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane, sg, partials);
        else if (DFlashM == 3) q4_gemm_k4_impl<3, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane, sg, partials);
        else if (DFlashM == 2) q4_gemm_k4_impl<2, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane, sg, partials);
        else q4_gemm_k4_impl<1, false>(x, codes, scales, biases, y, s.cols, s.rows, row, lane, sg, partials);
    }
}

// 2-rows-per-SIMD Q4 SwiGLU reading half4 x and writing half y:
// keeps base pointers + strides (cutting pointer regs in half) and half
// accumulators to avoid register spills up to M=8.
template <uint M>
inline void q4_swiglu_pair(device const half *x,
                           device const uchar *wg, device const ushort *sg_p, device const ushort *bg_p,
                           device const uchar *wu, device const ushort *su_p, device const ushort *bu_p,
                           device half *y, uint cols, uint rows, uint row, uint lane) {
    ulong ws = cols / 8;
    ulong ps = cols / 64;
    device const uint *g0 = reinterpret_cast<device const uint *>(wg) + ulong(row) * ws;
    device const uint *u0 = reinterpret_cast<device const uint *>(wu) + ulong(row) * ws;
    device const ushort *gs0 = sg_p + ulong(row) * ps, *gb0 = bg_p + ulong(row) * ps;
    device const ushort *us0 = su_p + ulong(row) * ps, *ub0 = bu_p + ulong(row) * ps;
    half ag0[M] = {}, au0[M] = {}, ag1[M] = {}, au1[M] = {};
    uint groups8 = cols / 8;
    uint g = lane, pg = lane >> 3;
    for (; g < groups8; g += 32, pg += 4) {
        uint pkg0 = g0[g], pku0 = u0[g], pkg1 = g0[ws + g], pku1 = u0[ws + g];
        half scg0 = half(dflash_bf16(gs0[pg])), big0 = half(dflash_bf16(gb0[pg]));
        half scu0 = half(dflash_bf16(us0[pg])), biu0 = half(dflash_bf16(ub0[pg]));
        half scg1 = half(dflash_bf16(gs0[ps + pg])), big1 = half(dflash_bf16(gb0[ps + pg]));
        half scu1 = half(dflash_bf16(us0[ps + pg])), biu1 = half(dflash_bf16(ub0[ps + pg]));
        half4 vg0 = half4(pkg0 & 15u, (pkg0 >> 4) & 15u, (pkg0 >> 8) & 15u, (pkg0 >> 12) & 15u) * scg0 + big0;
        half4 vu0 = half4(pku0 & 15u, (pku0 >> 4) & 15u, (pku0 >> 8) & 15u, (pku0 >> 12) & 15u) * scu0 + biu0;
        half4 vg1 = half4(pkg1 & 15u, (pkg1 >> 4) & 15u, (pkg1 >> 8) & 15u, (pkg1 >> 12) & 15u) * scg1 + big1;
        half4 vu1 = half4(pku1 & 15u, (pku1 >> 4) & 15u, (pku1 >> 8) & 15u, (pku1 >> 12) & 15u) * scu1 + biu1;
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            half4 xlo = reinterpret_cast<device const half4 *>(x + ulong(m) * cols)[2 * g];
            ag0[m] += dot(vg0, xlo);
            au0[m] += dot(vu0, xlo);
            ag1[m] += dot(vg1, xlo);
            au1[m] += dot(vu1, xlo);
        }
        vg0 = half4((pkg0 >> 16) & 15u, (pkg0 >> 20) & 15u, (pkg0 >> 24) & 15u, (pkg0 >> 28) & 15u) * scg0 + big0;
        vu0 = half4((pku0 >> 16) & 15u, (pku0 >> 20) & 15u, (pku0 >> 24) & 15u, (pku0 >> 28) & 15u) * scu0 + biu0;
        vg1 = half4((pkg1 >> 16) & 15u, (pkg1 >> 20) & 15u, (pkg1 >> 24) & 15u, (pkg1 >> 28) & 15u) * scg1 + big1;
        vu1 = half4((pku1 >> 16) & 15u, (pku1 >> 20) & 15u, (pku1 >> 24) & 15u, (pku1 >> 28) & 15u) * scu1 + biu1;
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            half4 xhi = reinterpret_cast<device const half4 *>(x + ulong(m) * cols)[2 * g + 1];
            ag0[m] += dot(vg0, xhi);
            au0[m] += dot(vu0, xhi);
            ag1[m] += dot(vg1, xhi);
            au1[m] += dot(vu1, xhi);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        float gv0 = simd_sum(float(ag0[m])), uv0 = simd_sum(float(au0[m]));
        float gv1 = simd_sum(float(ag1[m])), uv1 = simd_sum(float(au1[m]));
        if (lane == 0) {
            y[ulong(m) * rows + row] = half((gv0 * (1.0f / (1.0f + exp(-gv0)))) * uv0);
            y[ulong(m) * rows + row + 1] = half((gv1 * (1.0f / (1.0f + exp(-gv1)))) * uv1);
        }
    }
}

kernel void dflash_q4_swiglu(device const half *x [[buffer(0)]],
                             device const uchar *wg [[buffer(1)]],
                             device const ushort *sg_p [[buffer(2)]],
                             device const ushort *bg_p [[buffer(3)]],
                             device const uchar *wu [[buffer(4)]],
                             device const ushort *su_p [[buffer(5)]],
                             device const ushort *bu_p [[buffer(6)]],
                             device half *y [[buffer(7)]],
                             constant DFlashGemmShape &s [[buffer(8)]],
                             uint3 pos [[thread_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint row = (pos.x / 32) * 2;
    if (row + 1 >= s.rows) return;
    if (DFlashM == 8) q4_swiglu_pair<8>(x, wg, sg_p, bg_p, wu, su_p, bu_p, y, s.cols, s.rows, row, lane);
    else if (DFlashM == 7) q4_swiglu_pair<7>(x, wg, sg_p, bg_p, wu, su_p, bu_p, y, s.cols, s.rows, row, lane);
    else if (DFlashM == 6) q4_swiglu_pair<6>(x, wg, sg_p, bg_p, wu, su_p, bu_p, y, s.cols, s.rows, row, lane);
    else if (DFlashM == 5) q4_swiglu_pair<5>(x, wg, sg_p, bg_p, wu, su_p, bu_p, y, s.cols, s.rows, row, lane);
    else if (DFlashM == 4) q4_swiglu_pair<4>(x, wg, sg_p, bg_p, wu, su_p, bu_p, y, s.cols, s.rows, row, lane);
    else if (DFlashM == 3) q4_swiglu_pair<3>(x, wg, sg_p, bg_p, wu, su_p, bu_p, y, s.cols, s.rows, row, lane);
    else if (DFlashM == 2) q4_swiglu_pair<2>(x, wg, sg_p, bg_p, wu, su_p, bu_p, y, s.cols, s.rows, row, lane);
    else q4_swiglu_pair<1>(x, wg, sg_p, bg_p, wu, su_p, bu_p, y, s.cols, s.rows, row, lane);
}

template <uint M>
inline void dflash_q4_multi_run(device const uchar *x, device const uchar *weights,
                                device float *scratch, constant DFlashMultiShape &s,
                                uint row, uint lane) {
    uint t = 0;
    for (uint i = 1; i < s.count; ++i) {
        if (row >= s.targets[i].row_prefix) t = i;
    }
    DFlashMultiTarget tgt = s.targets[t];
    uint local_row = row - tgt.row_prefix;
    device const uchar *codes = weights + tgt.w_off;
    device const ushort *scales = reinterpret_cast<device const ushort *>(weights + tgt.sc_off);
    device const ushort *biases = reinterpret_cast<device const ushort *>(weights + tgt.bi_off);
    device float *y = scratch + tgt.out_off;
    if (s.x_f16) q4_gemm_pair<M, true>(x, codes, scales, biases, y, s.cols, tgt.rows, local_row, lane);
    else q4_gemm_pair<M, false>(x, codes, scales, biases, y, s.cols, tgt.rows, local_row, lane);
}

kernel void dflash_q4_multi(device const uchar *x [[buffer(0)]],
                            device const uchar *weights [[buffer(1)]],
                            device float *scratch [[buffer(2)]],
                            constant DFlashMultiShape &s [[buffer(3)]],
                            uint3 pos [[thread_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint row = (pos.x / 32) * 2;
    if (row >= s.total_rows) return;
    if (DFlashM == 8) dflash_q4_multi_run<8>(x, weights, scratch, s, row, lane);
    else if (DFlashM == 7) dflash_q4_multi_run<7>(x, weights, scratch, s, row, lane);
    else if (DFlashM == 6) dflash_q4_multi_run<6>(x, weights, scratch, s, row, lane);
    else if (DFlashM == 5) dflash_q4_multi_run<5>(x, weights, scratch, s, row, lane);
    else if (DFlashM == 4) dflash_q4_multi_run<4>(x, weights, scratch, s, row, lane);
    else if (DFlashM == 3) dflash_q4_multi_run<3>(x, weights, scratch, s, row, lane);
    else if (DFlashM == 2) dflash_q4_multi_run<2>(x, weights, scratch, s, row, lane);
    else dflash_q4_multi_run<1>(x, weights, scratch, s, row, lane);
}

// Low-register 4-rows-per-SIMD half-input draft vocabulary head reading the
// target's sequential uint4 BF16 group-64 lm_head weights with zero extra memory.
template <uint M>
inline void dflash_head_half_quad(device const half *x, device const uint *words, device float *y,
                                  constant Layout &s, device const ushort *scales, device const ushort *biases,
                                  uint rows, uint row, uint lane) {
    ulong ws = s.cols >> 3;
    ulong ps = s.cols >> 6;
    uint lg = lane >> 3;
    uint cols4 = s.cols >> 2;
    device const uint *w = words + ulong(row) * ws;
    device const ushort *sc = scales + ulong(row) * ps;
    device const ushort *bi = biases + ulong(row) * ps;
    device const half4 *x4 = reinterpret_cast<device const half4 *>(x);
    float sum0[M] = {}, sum1[M] = {}, sum2[M] = {}, sum3[M] = {};
    for (uint col = 0; col < s.cols; col += 256) {
        uint wi = (col >> 3) + lane;
        uint gi = (col >> 6) + lg;
        uint p0 = w[wi], p1 = w[ws + wi], p2 = w[2 * ws + wi], p3 = w[3 * ws + wi];
        half s0 = half(dflash_bf16(sc[gi])), b0 = half(dflash_bf16(bi[gi]));
        half s1 = half(dflash_bf16(sc[ps + gi])), b1 = half(dflash_bf16(bi[ps + gi]));
        half s2 = half(dflash_bf16(sc[2 * ps + gi])), b2 = half(dflash_bf16(bi[2 * ps + gi]));
        half s3 = half(dflash_bf16(sc[3 * ps + gi])), b3 = half(dflash_bf16(bi[3 * ps + gi]));
        half4 q0a = half4(p0 & 15u, (p0 >> 4) & 15u, (p0 >> 8) & 15u, (p0 >> 12) & 15u);
        half4 q0b = half4((p0 >> 16) & 15u, (p0 >> 20) & 15u, (p0 >> 24) & 15u, p0 >> 28);
        half4 q1a = half4(p1 & 15u, (p1 >> 4) & 15u, (p1 >> 8) & 15u, (p1 >> 12) & 15u);
        half4 q1b = half4((p1 >> 16) & 15u, (p1 >> 20) & 15u, (p1 >> 24) & 15u, p1 >> 28);
        half4 q2a = half4(p2 & 15u, (p2 >> 4) & 15u, (p2 >> 8) & 15u, (p2 >> 12) & 15u);
        half4 q2b = half4((p2 >> 16) & 15u, (p2 >> 20) & 15u, (p2 >> 24) & 15u, p2 >> 28);
        half4 q3a = half4(p3 & 15u, (p3 >> 4) & 15u, (p3 >> 8) & 15u, (p3 >> 12) & 15u);
        half4 q3b = half4((p3 >> 16) & 15u, (p3 >> 20) & 15u, (p3 >> 24) & 15u, p3 >> 28);
        uint xoff4 = (col >> 2) + lane * 2;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < M; ++i) {
            half4 xa = x4[ulong(i) * cols4 + xoff4];
            half4 xb = x4[ulong(i) * cols4 + xoff4 + 1];
            half sx = (xa.x + xa.y) + (xa.z + xa.w) + (xb.x + xb.y) + (xb.z + xb.w);
            sum0[i] += float(fma(dot(q0a, xa) + dot(q0b, xb), s0, sx * b0));
            sum1[i] += float(fma(dot(q1a, xa) + dot(q1b, xb), s1, sx * b1));
            sum2[i] += float(fma(dot(q2a, xa) + dot(q2b, xb), s2, sx * b2));
            sum3[i] += float(fma(dot(q3a, xa) + dot(q3b, xb), s3, sx * b3));
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < M; ++i) {
        float v0 = simd_sum(sum0[i]);
        float v1 = simd_sum(sum1[i]);
        float v2 = simd_sum(sum2[i]);
        float v3 = simd_sum(sum3[i]);
        if (lane == 0) {
            ulong base = ulong(i) * rows + row;
            y[base] = v0;
            y[base + 1] = v1;
            y[base + 2] = v2;
            y[base + 3] = v3;
        }
    }
}

kernel void dflash_head_half(device const half *x [[buffer(0)]],
                             device const uint *words [[buffer(1)]],
                             device float *y [[buffer(2)]],
                             constant Layout &s [[buffer(3)]],
                             device const ushort *scales [[buffer(4)]],
                             device const ushort *biases [[buffer(5)]],
                             uint3 pos [[thread_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint row = (pos.x / 32) * 4;
    uint rows = s.lane_tile;
    if (row + 3 >= rows) return;
    if (DFlashM == 8) dflash_head_half_quad<8>(x, words, y, s, scales, biases, rows, row, lane);
    else if (DFlashM == 7) dflash_head_half_quad<7>(x, words, y, s, scales, biases, rows, row, lane);
    else if (DFlashM == 6) dflash_head_half_quad<6>(x, words, y, s, scales, biases, rows, row, lane);
    else if (DFlashM == 5) dflash_head_half_quad<5>(x, words, y, s, scales, biases, rows, row, lane);
    else if (DFlashM == 4) dflash_head_half_quad<4>(x, words, y, s, scales, biases, rows, row, lane);
    else if (DFlashM == 3) dflash_head_half_quad<3>(x, words, y, s, scales, biases, rows, row, lane);
    else if (DFlashM == 2) dflash_head_half_quad<2>(x, words, y, s, scales, biases, rows, row, lane);
    else dflash_head_half_quad<1>(x, words, y, s, scales, biases, rows, row, lane);
}

struct DFlashNormShape {
    uint dim, out_f16;
    float eps;
};

// Standard RMSNorm (no +1 offset): y = x * rsqrt(mean(x^2) + eps) * bf16(w).
// Fast path for dim == 2048 & size == 512 keeps float4 in registers (safe in-place even for out_f16).
kernel void dflash_rms_norm(device const float *x [[buffer(0)]],
                            device const ushort *w [[buffer(1)]],
                            device uchar *y_raw [[buffer(2)]],
                            constant DFlashNormShape &s [[buffer(3)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint size [[threads_per_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[16];
    device const float *xr = x + ulong(row) * s.dim;
    if (s.dim == 2048u && size == 512u) {
        float4 v = reinterpret_cast<device const float4 *>(xr)[tid];
        float ss = simd_sum(dot(v, v));
        if (lane == 0) partials[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float total = simd_sum(lane < 16 ? partials[lane] : 0.0f);
            if (lane == 0) partials[0] = rsqrt(total / 2048.0f + s.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 res = v * partials[0] * dflash_bf16x4(reinterpret_cast<device const ushort4 *>(w)[tid]);
        if (s.out_f16) {
            reinterpret_cast<device half4 *>(reinterpret_cast<device half *>(y_raw) + ulong(row) * 2048u)[tid] = half4(res);
        } else {
            reinterpret_cast<device float4 *>(reinterpret_cast<device float *>(y_raw) + ulong(row) * 2048u)[tid] = res;
        }
        return;
    }
    float ss = 0.0f;
    for (uint i = tid; i < s.dim; i += size) {
        float v = xr[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) partials[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = size / 32;
    if (sg == 0) {
        float total = lane < nsg ? partials[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0) partials[0] = rsqrt(total / float(s.dim) + s.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = partials[0];
    if (s.out_f16) {
        device half *yr_h = reinterpret_cast<device half *>(y_raw) + ulong(row) * s.dim;
        for (uint i = tid; i < s.dim; i += size) yr_h[i] = half(clamp(xr[i] * inv * dflash_bf16(w[i]), -65504.0f, 65504.0f));
    } else {
        device float *yr = reinterpret_cast<device float *>(y_raw) + ulong(row) * s.dim;
        for (uint i = tid; i < s.dim; i += size) yr[i] = xr[i] * inv * dflash_bf16(w[i]);
    }
}

struct DFlashConvShape {
    uint hidden, length, ks, group_size, set, add_residual, out_f16;
};

// Exact DFlash2 _grouped_dynamic_convolve. Uses float4 when hidden & group_size
// are multiples of 4 (dispatched with length * (hidden / 4) threads).
kernel void dflash_conv(device const float *x [[buffer(0)]],
                        device const float *dyn [[buffer(1)]],
                        device const ushort *base [[buffer(2)]],
                        device uchar *dst_raw [[buffer(3)]],
                        constant DFlashConvShape &s [[buffer(4)]],
                        uint e [[thread_position_in_grid]]) {
    if ((s.hidden & 3u) == 0 && (s.group_size & 3u) == 0) {
        uint h4 = s.hidden >> 2;
        uint total4 = s.length * h4;
        if (e >= total4) return;
        uint c4 = e % h4;
        uint t = e / h4;
        uint groups = s.hidden / s.group_size;
        uint g = (c4 << 2) / s.group_size;
        device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
        device const ushort4 *b4 = reinterpret_cast<device const ushort4 *>(base);
        float4 acc = float4(0.0f);
        for (uint o = 0; o < s.ks; ++o) {
            if (t >= o) {
                float4 xv = x4[e - o * h4];
                float4 bv = dflash_bf16x4(b4[(s.set * s.ks + o) * h4 + c4]);
                float dv = dyn[((t * 2 + s.set) * s.ks + o) * groups + g];
                acc += (bv + dv) * xv;
            }
        }
        if (s.out_f16) {
            device half4 *dh4 = reinterpret_cast<device half4 *>(dst_raw);
            dh4[e] = half4(clamp(acc, float4(-65504.0f), float4(65504.0f)));
        } else {
            device float4 *d4 = reinterpret_cast<device float4 *>(dst_raw);
            d4[e] = s.add_residual ? (d4[e] + acc) : acc;
        }
        return;
    }
    uint total = s.length * s.hidden;
    if (e >= total) return;
    uint c = e % s.hidden;
    uint t = e / s.hidden;
    uint groups = s.hidden / s.group_size;
    uint g = c / s.group_size;
    float acc = 0.0f;
    for (uint o = 0; o < s.ks; ++o) {
        if (t >= o) {
            float xv = x[e - o * s.hidden];
            float b = dflash_bf16(base[(s.set * s.ks + o) * s.hidden + c]);
            float d = dyn[((t * 2 + s.set) * s.ks + o) * groups + g];
            acc += (b + d) * xv;
        }
    }
    if (s.out_f16) {
        reinterpret_cast<device half *>(dst_raw)[e] = half(clamp(acc, -65504.0f, 65504.0f));
    } else {
        device float *dst = reinterpret_cast<device float *>(dst_raw);
        dst[e] = s.add_residual ? (dst[e] + acc) : acc;
    }
}

struct DFlashConvNormShape {
    uint hidden, length, ks, group_size, set, skip_first, write_half;
    float eps;
};

// Fused conv.finish (set=1) + residual add into h + RMSNorm into norm_out.
// Fast path (hidden == 2048, size == 512): 1 float4 per thread kept in registers
// across the RMS reduction, eliminating DRAM re-reads of h and using only 64 B SRAM.
kernel void dflash_conv_res_norm(device const float *branch [[buffer(0)]],
                                 device const float *dyn [[buffer(1)]],
                                 device const ushort *base [[buffer(2)]],
                                 device float *h [[buffer(3)]],
                                 device const ushort *norm_w [[buffer(4)]],
                                 device float *norm_out [[buffer(5)]],
                                 constant DFlashConvNormShape &s [[buffer(6)]],
                                 device half *norm_out_h [[buffer(7)]],
                                 uint t [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint size [[threads_per_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[16];
    uint groups = s.hidden / s.group_size;
    ulong row_off = ulong(t) * s.hidden;
    bool write_norm = !s.skip_first || t > 0;
    if (s.hidden == 2048u && size == 512u && (s.group_size & 3u) == 0) {
        uint g = (tid << 2) / s.group_size;
        device const ushort4 *base4 = reinterpret_cast<device const ushort4 *>(base);
        device float4 *h4 = reinterpret_cast<device float4 *>(h + row_off);
        float4 acc = float4(0.0f);
        for (uint o = 0; o < s.ks; ++o) {
            if (t >= o) {
                float4 xv = reinterpret_cast<device const float4 *>(branch + row_off - ulong(o) * 2048u)[tid];
                float4 bv = dflash_bf16x4(base4[(s.set * s.ks + o) * 512u + tid]);
                float dv = dyn[((t * 2 + s.set) * s.ks + o) * groups + g];
                acc += (bv + dv) * xv;
            }
        }
        float4 val = h4[tid] + acc;
        h4[tid] = val;
        if (!write_norm) return;
        float ss = simd_sum(dot(val, val));
        if (lane == 0) partials[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float total = simd_sum(lane < 16 ? partials[lane] : 0.0f);
            if (lane == 0) partials[0] = rsqrt(total / 2048.0f + s.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = partials[0];
        ulong dst_row = ulong(s.skip_first ? (t - 1) : t) * 2048u;
        device float4 *yr4 = reinterpret_cast<device float4 *>(norm_out + dst_row);
        device const ushort4 *nw4 = reinterpret_cast<device const ushort4 *>(norm_w);
        float4 res = val * inv * dflash_bf16x4(nw4[tid]);
        yr4[tid] = res;
        if (s.write_half) {
            reinterpret_cast<device half4 *>(norm_out_h + dst_row)[tid] = half4(res);
        }
        return;
    }
    float ss = 0.0f;
    for (uint c = tid; c < s.hidden; c += size) {
        uint g = c / s.group_size;
        float acc = 0.0f;
        for (uint o = 0; o < s.ks; ++o) {
            if (t >= o) {
                float xv = branch[row_off - ulong(o) * s.hidden + c];
                float b = dflash_bf16(base[(s.set * s.ks + o) * s.hidden + c]);
                float d = dyn[((t * 2 + s.set) * s.ks + o) * groups + g];
                acc += (b + d) * xv;
            }
        }
        float val = h[row_off + c] + acc;
        h[row_off + c] = val;
        if (write_norm) ss += val * val;
    }
    if (!write_norm) return;
    ss = simd_sum(ss);
    if (lane == 0) partials[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = size / 32;
    if (sg == 0) {
        float total = lane < nsg ? partials[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0) partials[0] = rsqrt(total / float(s.hidden) + s.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = partials[0];
    ulong dst_row = ulong(s.skip_first ? (t - 1) : t) * s.hidden;
    device float *yr = norm_out + dst_row;
    device half *yr_h = norm_out_h + dst_row;
    for (uint c = tid; c < s.hidden; c += size) {
        float res = h[row_off + c] * inv * dflash_bf16(norm_w[c]);
        yr[c] = res;
        if (s.write_half) yr_h[c] = half(clamp(res, -65504.0f, 65504.0f));
    }
}

struct DFlashRopeShape {
    uint count, nq, nk, hd, ring_cap, pos_base;
    float eps, theta;
};

inline void rms_rope_head_f16(device const float *src, device half *dst, device const ushort *w,
                              uint hd, uint pos, float eps, float theta, uint lane) {
    float ss = 0.0f;
    for (uint i = lane; i < hd; i += 32) {
        float v = src[i];
        ss += v * v;
    }
    float inv = rsqrt(simd_sum(ss) / float(hd) + eps);
    uint half_d = hd / 2;
    float neg_log2_step = -log2(theta) / float(half_d);
    for (uint i = lane; i < half_d; i += 32) {
        float a = src[i] * inv * dflash_bf16(w[i]);
        float b = src[i + half_d] * inv * dflash_bf16(w[i + half_d]);
        float angle = float(pos) * exp2(float(i) * neg_log2_step);
        float sn = sin(angle), cs = cos(angle);
        dst[i] = half(clamp(a * cs - b * sn, -65504.0f, 65504.0f));
        dst[i + half_d] = half(clamp(a * sn + b * cs, -65504.0f, 65504.0f));
    }
}

// Normalize + NeoX RoPE context K and store FP16 (K, V) into ring buffer [2, ring_cap, nk * hd].
kernel void dflash_ctx_kv_write(device const float *ck [[buffer(0)]],
                                device const float *cv [[buffer(1)]],
                                device const ushort *k_norm [[buffer(2)]],
                                device half *kv_cache [[buffer(3)]],
                                constant DFlashRopeShape &s [[buffer(4)]],
                                uint2 pos [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint h = pos.x, t = pos.y;
    uint kv_dim = s.nk * s.hd;
    uint abs_pos = s.pos_base + t;
    uint slot = abs_pos % s.ring_cap;
    device const float *k_src = ck + ulong(t) * kv_dim + h * s.hd;
    device const float *v_src = cv + ulong(t) * kv_dim + h * s.hd;
    device half *k_dst = kv_cache + ulong(slot) * kv_dim + h * s.hd;
    device half *v_dst = kv_cache + ulong(s.ring_cap + slot) * kv_dim + h * s.hd;
    rms_rope_head_f16(k_src, k_dst, k_norm, s.hd, abs_pos, s.eps, s.theta, lane);
    for (uint i = lane; i < s.hd; i += 32) v_dst[i] = half(clamp(v_src[i], -65504.0f, 65504.0f));
}

struct DFlashAttnShape {
    uint block_len, nq, nk, hd, ring_cap, window, total_ctx, ctx_min_valid, causal, out_f16, splits;
    float eps, theta;
};

// Normalize + NeoX RoPE one head directly from device memory into threadgroup SRAM.
inline void rms_rope_head_tg(device const float *src, threadgroup float *dst, device const ushort *w,
                             uint hd, uint pos, float eps, float theta, float extra_scale, uint lane) {
    float ss = 0.0f;
    for (uint i = lane; i < hd; i += 32) {
        float v = src[i];
        ss += v * v;
    }
    float inv = rsqrt(simd_sum(ss) / float(hd) + eps) * extra_scale;
    uint half_d = hd / 2;
    float neg_log2_step = -log2(theta) / float(half_d);
    for (uint i = lane; i < half_d; i += 32) {
        float a = src[i] * inv * dflash_bf16(w[i]);
        float b = src[i + half_d] * inv * dflash_bf16(w[i + half_d]);
        float angle = float(pos) * exp2(float(i) * neg_log2_step);
        float sn = sin(angle), cs = cos(angle);
        dst[i] = a * cs - b * sn;
        dst[i + half_d] = a * sn + b * cs;
    }
}

// Fused Q/K RMSNorm + NeoX RoPE + striped online-softmax GQA over ring context KV
// + block KV. Eliminates DFlashPropQk kernel launch, barrier, and s_q/s_pk round-trips.
// 4 SIMD groups (128 threads) per (query_head, block_pos). Supports hd <= 128, block_len <= 8.
kernel void dflash_attn(device const float *q [[buffer(0)]],
                        device const half *kv_cache [[buffer(1)]],
                        device const float *pk [[buffer(2)]],
                        device const float *pv [[buffer(3)]],
                        device uchar *out_raw [[buffer(4)]],
                        device const ushort *q_norm [[buffer(5)]],
                        device const ushort *k_norm [[buffer(6)]],
                        constant DFlashAttnShape &s [[buffer(7)]],
                        uint2 pos [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint STRIPES = 4;
    threadgroup float tg_acc[STRIPES * 128];
    threadgroup float tg_pk[8 * 128];
    threadgroup float tg_q[128];
    threadgroup float tg_best[STRIPES];
    threadgroup float tg_sum[STRIPES];

    uint h = pos.x, b = pos.y;
    uint kv_h = h / (s.nq / s.nk);
    uint kv_dim = s.nk * s.hd;
    uint q_pos = s.total_ctx + b;
    uint min_pos = (q_pos + 1 > s.window) ? (q_pos + 1 - s.window) : 0;
    uint ctx_lo = min(max(min_pos, s.ctx_min_valid), s.total_ctx);
    uint ctx_count = s.total_ctx - ctx_lo;
    uint blk_count = s.causal ? (b + 1) : s.block_len;
    uint total_keys = ctx_count + blk_count;
    float scale = rsqrt(float(s.hd));

    // Cooperatively normalize + RoPE Q (in sg==0) and all visible block K's across 4 SIMDs.
    if (sg == 0) {
        device const float *qp = q + ulong(b) * s.nq * s.hd + h * s.hd;
        rms_rope_head_tg(qp, tg_q, q_norm, s.hd, q_pos, s.eps, s.theta, scale, lane);
    }
    for (uint bi = sg; bi < blk_count; bi += STRIPES) {
        device const float *kp = pk + ulong(bi) * kv_dim + kv_h * s.hd;
        rms_rope_head_tg(kp, tg_pk + bi * 128, k_norm, s.hd, s.total_ctx + bi, s.eps, s.theta, 1.0f, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float qv[4] = {};
    float acc[4] = {};
    for (uint j = 0; j < 4; ++j) {
        uint d = lane + j * 32;
        if (d < s.hd) qv[j] = tg_q[d];
    }

    float best = -INFINITY;
    float sum = 0.0f;
    for (uint idx = sg; idx < total_keys; idx += STRIPES) {
        float part = 0.0f;
        float vv[4] = {};
        if (idx < ctx_count) {
            uint slot = (ctx_lo + idx) % s.ring_cap;
            device const half *kp = kv_cache + ulong(slot) * kv_dim + kv_h * s.hd;
            device const half *vp = kv_cache + ulong(s.ring_cap + slot) * kv_dim + kv_h * s.hd;
            for (uint j = 0; j < 4; ++j) {
                uint d = lane + j * 32;
                if (d < s.hd) {
                    part += qv[j] * float(kp[d]);
                    vv[j] = float(vp[d]);
                }
            }
        } else {
            uint bi = idx - ctx_count;
            threadgroup const float *kp = tg_pk + bi * 128;
            device const float *vp = pv + ulong(bi) * kv_dim + kv_h * s.hd;
            for (uint j = 0; j < 4; ++j) {
                uint d = lane + j * 32;
                if (d < s.hd) {
                    part += qv[j] * kp[d];
                    vv[j] = vp[d];
                }
            }
        }
        float score = simd_sum(part);
        if (score > best) {
            float keep = (best == -INFINITY) ? 0.0f : exp(best - score);
            sum = sum * keep + 1.0f;
            for (uint j = 0; j < 4; ++j) {
                uint d = lane + j * 32;
                if (d < s.hd) acc[j] = acc[j] * keep + vv[j];
            }
            best = score;
        } else {
            float p = exp(score - best);
            sum += p;
            for (uint j = 0; j < 4; ++j) {
                uint d = lane + j * 32;
                if (d < s.hd) acc[j] += p * vv[j];
            }
        }
    }

    for (uint j = 0; j < 4; ++j) {
        uint d = lane + j * 32;
        if (d < s.hd) tg_acc[sg * 128 + d] = acc[j];
    }
    if (lane == 0) {
        tg_best[sg] = best;
        tg_sum[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tid = sg * 32 + lane;
    if (tid < s.hd) {
        float top = -INFINITY;
        for (uint g = 0; g < STRIPES; ++g) top = max(top, tg_best[g]);
        float total = 0.0f, value = 0.0f;
        if (top > -INFINITY) {
            for (uint g = 0; g < STRIPES; ++g) {
                if (tg_best[g] > -INFINITY) {
                    float w = exp(tg_best[g] - top);
                    total += tg_sum[g] * w;
                    value += tg_acc[g * 128 + tid] * w;
                }
            }
        }
        float res = total > 0.0f ? (value / total) : 0.0f;
        ulong oidx = ulong(b) * s.nq * s.hd + h * s.hd + tid;
        if (s.out_f16) reinterpret_cast<device half *>(out_raw)[oidx] = half(res);
        else reinterpret_cast<device float *>(out_raw)[oidx] = res;
    }
}

inline void rms_rope_head_tg_128(device const float *src, threadgroup float *dst, device const ushort *w,
                                 uint pos, float eps, float theta, float extra_scale, uint lane) {
    float4 v = reinterpret_cast<device const float4 *>(src)[lane];
    float inv = rsqrt(simd_sum(dot(v, v)) / 128.0f + eps) * extra_scale;
    float neg_log2_step = -log2(theta) / 64.0f;
    #pragma clang loop unroll(full)
    for (uint p = 0; p < 2; ++p) {
        uint i = lane + p * 32;
        float a = src[i] * inv * dflash_bf16(w[i]);
        float b = src[i + 64] * inv * dflash_bf16(w[i + 64]);
        float angle = float(pos) * exp2(float(i) * neg_log2_step);
        float sn = sin(angle), cs = cos(angle);
        dst[i] = a * cs - b * sn;
        dst[i + 64] = a * sn + b * cs;
    }
}

// Specialized 2-Q-head-per-TG float4-coalesced fused Q/K RMSNorm + NeoX RoPE + GQA
// for hd == 128 and even (nq / nk). Halves redundant KV reads & block-K RoPE work
// while dispatching 8 * block_len TGs (~40 TGs on M5 Max = full core occupancy).
kernel void dflash_attn_128(device const float *q [[buffer(0)]],
                            device const half *kv_cache [[buffer(1)]],
                            device const float *pk [[buffer(2)]],
                            device const float *pv [[buffer(3)]],
                            device uchar *out_raw [[buffer(4)]],
                            device const ushort *q_norm [[buffer(5)]],
                            device const ushort *k_norm [[buffer(6)]],
                            constant DFlashAttnShape &s [[buffer(7)]],
                            uint2 pos [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint STRIPES = 4;
    threadgroup float tg_acc[2 * STRIPES * 128];
    threadgroup float tg_pk[8 * 128];
    threadgroup float tg_q[2 * 128];
    threadgroup float tg_best[2 * STRIPES];
    threadgroup float tg_sum[2 * STRIPES];

    uint h0 = pos.x * 2, h1 = h0 + 1, b = pos.y;
    uint kv_h = h0 / (s.nq / s.nk);
    uint kv_dim = s.nk * 128u;
    uint q_pos = s.total_ctx + b;
    uint min_pos = (q_pos + 1 > s.window) ? (q_pos + 1 - s.window) : 0;
    uint ctx_lo = min(max(min_pos, s.ctx_min_valid), s.total_ctx);
    uint ctx_count = s.total_ctx - ctx_lo;
    uint blk_count = s.causal ? (b + 1) : s.block_len;
    uint total_keys = ctx_count + blk_count;
    float scale = rsqrt(128.0f);

    if (sg == 0) {
        rms_rope_head_tg_128(q + ulong(b) * s.nq * 128u + h0 * 128u, tg_q, q_norm, q_pos, s.eps, s.theta, scale, lane);
    } else if (sg == 1) {
        rms_rope_head_tg_128(q + ulong(b) * s.nq * 128u + h1 * 128u, tg_q + 128, q_norm, q_pos, s.eps, s.theta, scale, lane);
    }
    for (uint bi = (sg ^ 2u); bi < blk_count; bi += STRIPES) {
        rms_rope_head_tg_128(pk + ulong(bi) * kv_dim + kv_h * 128u, tg_pk + bi * 128, k_norm, s.total_ctx + bi, s.eps, s.theta, 1.0f, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 q0 = reinterpret_cast<threadgroup const float4 *>(tg_q)[lane];
    float4 q1 = reinterpret_cast<threadgroup const float4 *>(tg_q + 128)[lane];
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    float best0 = -INFINITY, sum0 = 0.0f;
    float best1 = -INFINITY, sum1 = 0.0f;

    for (uint idx = sg; idx < total_keys; idx += STRIPES) {
        float4 kv, vv;
        if (idx < ctx_count) {
            uint slot = (ctx_lo + idx) % s.ring_cap;
            kv = float4(reinterpret_cast<device const half4 *>(kv_cache + ulong(slot) * kv_dim + kv_h * 128u)[lane]);
            vv = float4(reinterpret_cast<device const half4 *>(kv_cache + ulong(s.ring_cap + slot) * kv_dim + kv_h * 128u)[lane]);
        } else {
            uint bi = idx - ctx_count;
            kv = reinterpret_cast<threadgroup const float4 *>(tg_pk + bi * 128)[lane];
            vv = reinterpret_cast<device const float4 *>(pv + ulong(bi) * kv_dim + kv_h * 128u)[lane];
        }
        float s0 = simd_sum(dot(q0, kv));
        if (s0 > best0) {
            float keep = (best0 == -INFINITY) ? 0.0f : exp(best0 - s0);
            sum0 = sum0 * keep + 1.0f;
            acc0 = acc0 * keep + vv;
            best0 = s0;
        } else {
            float p = exp(s0 - best0);
            sum0 += p;
            acc0 += p * vv;
        }
        float s1 = simd_sum(dot(q1, kv));
        if (s1 > best1) {
            float keep = (best1 == -INFINITY) ? 0.0f : exp(best1 - s1);
            sum1 = sum1 * keep + 1.0f;
            acc1 = acc1 * keep + vv;
            best1 = s1;
        } else {
            float p = exp(s1 - best1);
            sum1 += p;
            acc1 += p * vv;
        }
    }

    reinterpret_cast<threadgroup float4 *>(tg_acc + sg * 128)[lane] = acc0;
    reinterpret_cast<threadgroup float4 *>(tg_acc + (STRIPES + sg) * 128)[lane] = acc1;
    if (lane == 0) {
        tg_best[sg] = best0;
        tg_sum[sg] = sum0;
        tg_best[STRIPES + sg] = best1;
        tg_sum[STRIPES + sg] = sum1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tid = sg * 32 + lane;
    #pragma clang loop unroll(full)
    for (uint qh = 0; qh < 2; ++qh) {
        uint bo = qh * STRIPES;
        float top = max(max(tg_best[bo], tg_best[bo + 1]), max(tg_best[bo + 2], tg_best[bo + 3]));
        float total = 0.0f, value = 0.0f;
        if (top > -INFINITY) {
            #pragma clang loop unroll(full)
            for (uint g = 0; g < STRIPES; ++g) {
                if (tg_best[bo + g] > -INFINITY) {
                    float w = exp(tg_best[bo + g] - top);
                    total += tg_sum[bo + g] * w;
                    value += tg_acc[(bo + g) * 128 + tid] * w;
                }
            }
        }
        float res = total > 0.0f ? (value / total) : 0.0f;
        ulong oidx = ulong(b) * s.nq * 128u + (h0 + qh) * 128u + tid;
        if (s.out_f16) reinterpret_cast<device half *>(out_raw)[oidx] = half(res);
        else reinterpret_cast<device float *>(out_raw)[oidx] = res;
    }
}

// High-occupancy 4-Q-head-per-TG, 8-stripe (256 threads) fused Q/K RMSNorm + NeoX RoPE + GQA
// for hd == 128 and (nq / nk) % 4 == 0: halves KV reads & doubles stripe parallelism vs 2-head 4-stripe.
kernel void dflash_attn_128_q4(device const float *q [[buffer(0)]],
                               device const half *kv_cache [[buffer(1)]],
                               device const float *pk [[buffer(2)]],
                               device const float *pv [[buffer(3)]],
                               device uchar *out_raw [[buffer(4)]],
                               device const ushort *q_norm [[buffer(5)]],
                               device const ushort *k_norm [[buffer(6)]],
                               constant DFlashAttnShape &s [[buffer(7)]],
                               uint2 pos [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint QH = 4;
    constexpr uint STRIPES = 8;
    threadgroup float tg_acc[QH * STRIPES * 128];
    threadgroup float tg_pk[8 * 128];
    threadgroup float tg_q[QH * 128];
    threadgroup float tg_best[QH * STRIPES];
    threadgroup float tg_sum[QH * STRIPES];

    uint h0 = pos.x * QH, b = pos.y;
    uint kv_h = h0 / (s.nq / s.nk);
    uint kv_dim = s.nk * 128u;
    uint q_pos = s.total_ctx + b;
    uint min_pos = (q_pos + 1 > s.window) ? (q_pos + 1 - s.window) : 0;
    uint ctx_lo = min(max(min_pos, s.ctx_min_valid), s.total_ctx);
    uint ctx_count = s.total_ctx - ctx_lo;
    uint blk_count = s.causal ? (b + 1) : s.block_len;
    uint total_keys = ctx_count + blk_count;
    float scale = rsqrt(128.0f);

    if (sg < QH) {
        rms_rope_head_tg_128(q + ulong(b) * s.nq * 128u + (h0 + sg) * 128u, tg_q + sg * 128u, q_norm, q_pos, s.eps, s.theta, scale, lane);
    }
    for (uint bi = (sg ^ 4u); bi < blk_count; bi += STRIPES) {
        rms_rope_head_tg_128(pk + ulong(bi) * kv_dim + kv_h * 128u, tg_pk + bi * 128u, k_norm, s.total_ctx + bi, s.eps, s.theta, 1.0f, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 qv[QH], acc[QH];
    float best[QH], sum[QH];
    #pragma clang loop unroll(full)
    for (uint qh = 0; qh < QH; ++qh) {
        qv[qh] = reinterpret_cast<threadgroup const float4 *>(tg_q + qh * 128u)[lane];
        acc[qh] = float4(0.0f);
        best[qh] = -INFINITY;
        sum[qh] = 0.0f;
    }

    for (uint idx = sg; idx < total_keys; idx += STRIPES) {
        float4 kv, vv;
        if (idx < ctx_count) {
            uint slot = (ctx_lo + idx) % s.ring_cap;
            kv = float4(reinterpret_cast<device const half4 *>(kv_cache + ulong(slot) * kv_dim + kv_h * 128u)[lane]);
            vv = float4(reinterpret_cast<device const half4 *>(kv_cache + ulong(s.ring_cap + slot) * kv_dim + kv_h * 128u)[lane]);
        } else {
            uint bi = idx - ctx_count;
            kv = reinterpret_cast<threadgroup const float4 *>(tg_pk + bi * 128u)[lane];
            vv = reinterpret_cast<device const float4 *>(pv + ulong(bi) * kv_dim + kv_h * 128u)[lane];
        }
        #pragma clang loop unroll(full)
        for (uint qh = 0; qh < QH; ++qh) {
            float sc = simd_sum(dot(qv[qh], kv));
            if (sc > best[qh]) {
                float keep = (best[qh] == -INFINITY) ? 0.0f : exp(best[qh] - sc);
                sum[qh] = sum[qh] * keep + 1.0f;
                acc[qh] = acc[qh] * keep + vv;
                best[qh] = sc;
            } else {
                float p = exp(sc - best[qh]);
                sum[qh] += p;
                acc[qh] += p * vv;
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint qh = 0; qh < QH; ++qh) {
        reinterpret_cast<threadgroup float4 *>(tg_acc + (qh * STRIPES + sg) * 128u)[lane] = acc[qh];
        if (lane == 0) {
            tg_best[qh * STRIPES + sg] = best[qh];
            tg_sum[qh * STRIPES + sg] = sum[qh];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tid = sg * 32u + lane;
    if (tid < 128u) {
        #pragma clang loop unroll(full)
        for (uint qh = 0; qh < QH; ++qh) {
            uint bo = qh * STRIPES;
            float top = -INFINITY;
            #pragma clang loop unroll(full)
            for (uint g = 0; g < STRIPES; ++g) top = max(top, tg_best[bo + g]);
            float total = 0.0f, value = 0.0f;
            if (top > -INFINITY) {
                #pragma clang loop unroll(full)
                for (uint g = 0; g < STRIPES; ++g) {
                    if (tg_best[bo + g] > -INFINITY) {
                        float w = exp(tg_best[bo + g] - top);
                        total += tg_sum[bo + g] * w;
                        value += tg_acc[(bo + g) * 128u + tid] * w;
                    }
                }
            }
            float res = total > 0.0f ? (value / total) : 0.0f;
            ulong oidx = ulong(b) * s.nq * 128u + (h0 + qh) * 128u + tid;
            if (s.out_f16) reinterpret_cast<device half *>(out_raw)[oidx] = half(res);
            else reinterpret_cast<device float *>(out_raw)[oidx] = res;
        }
    }
}

// Block-shared Split-K FP16-KV attention for hd == 128, (nq / nk) % 4 == 0, block_len <= 8:
// Each TG (256 threads = 8 SIMDs) owns 4 Q heads x ALL block_len tokens (32 queries) and
// streams a split of the FP16 KV ring ONCE into 8 KB threadgroup SRAM via 128-bit coalesced
// uint4 loads -> 16x less KV DRAM traffic than per-token FP32 attention.
kernel void dflash_attn_128_blk_split(device const float *q [[buffer(0)]],
                                      device const half *kv_cache [[buffer(1)]],
                                      device const float *pk [[buffer(2)]],
                                      device const float *pv [[buffer(3)]],
                                      device float *partial_o [[buffer(4)]],
                                      device const ushort *q_norm [[buffer(5)]],
                                      device const ushort *k_norm [[buffer(6)]],
                                      constant DFlashAttnShape &s [[buffer(7)]],
                                      device float2 *partial_ml [[buffer(8)]],
                                      uint2 pos [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint QH = 4;
    constexpr uint TK = 16;
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    threadgroup uint4 tg_k_raw[TK * 16]; // 4 KB (aliases float[8][128] or half[16][128])
    threadgroup uint4 tg_v_raw[TK * 16]; // 4 KB (half[16][128])

    uint h0 = pos.x * QH;
    uint sp = pos.y;
    uint kv_h = h0 / (s.nq / s.nk);
    uint kv_dim = s.nk * 128u;
    float scale = rsqrt(128.0f) * kLog2E;
    bool pow2_cap = (s.ring_cap & (s.ring_cap - 1u)) == 0u;
    uint cap_mask = s.ring_cap - 1u;

    threadgroup float *tg_tmp = reinterpret_cast<threadgroup float *>(tg_k_raw);
    half4 qv[QH];
    float4 acc[QH];
    float best[QH], sum[QH];
    if (sg < s.block_len) {
        uint q_pos = s.total_ctx + sg;
        #pragma clang loop unroll(full)
        for (uint qh = 0; qh < QH; ++qh) {
            rms_rope_head_tg_128(q + ulong(sg) * s.nq * 128u + (h0 + qh) * 128u,
                                 tg_tmp + sg * 128u, q_norm, q_pos, s.eps, s.theta, scale, lane);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            qv[qh] = half4(reinterpret_cast<threadgroup const float4 *>(tg_tmp + sg * 128u)[lane]);
            acc[qh] = float4(0.0f);
            best[qh] = -INFINITY;
            sum[qh] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint min_pos0 = (s.total_ctx + 1u > s.window) ? (s.total_ctx + 1u - s.window) : 0u;
    uint ctx_lo = min(max(min_pos0, s.ctx_min_valid), s.total_ctx);
    uint ctx_count = s.total_ctx - ctx_lo;
    uint c_chunk = (ctx_count + s.splits - 1u) / s.splits;
    uint c_start = sp * c_chunk;
    uint c_end = min(ctx_count, c_start + c_chunk);

    uint my_min_pos = max((s.total_ctx + sg + 1u > s.window) ? (s.total_ctx + sg + 1u - s.window) : 0u, s.ctx_min_valid);
    uint kv_u4_stride = s.nk * 16u;
    device const uint4 *kv_u4 = reinterpret_cast<device const uint4 *>(kv_cache);
    uint t_k = tid >> 4;
    uint t_v = tid & 15u;
    ulong v_ring_u4 = ulong(s.ring_cap) * kv_u4_stride;

    for (uint tile_base = c_start; tile_base < c_end; tile_base += TK) {
        uint n_tile = min(TK, c_end - tile_base);
        if (t_k < n_tile) {
            uint kpos = ctx_lo + tile_base + t_k;
            uint slot = pow2_cap ? (kpos & cap_mask) : (kpos % s.ring_cap);
            ulong base_u4 = ulong(slot) * kv_u4_stride + ulong(kv_h) * 16u + t_v;
            tg_k_raw[t_k * 16u + t_v] = kv_u4[base_u4];
            tg_v_raw[t_k * 16u + t_v] = kv_u4[v_ring_u4 + base_u4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < s.block_len) {
            threadgroup const half4 *tk_h4 = reinterpret_cast<threadgroup const half4 *>(tg_k_raw);
            threadgroup const half4 *tv_h4 = reinterpret_cast<threadgroup const half4 *>(tg_v_raw);
            bool all_valid = (ctx_lo + tile_base >= my_min_pos);
            uint j = 0u;
            if (all_valid) {
                for (; j + 3u < n_tile; j += 4u) {
                    half4 k0 = tk_h4[(j + 0u) * 32u + lane];
                    half4 k1 = tk_h4[(j + 1u) * 32u + lane];
                    half4 k2 = tk_h4[(j + 2u) * 32u + lane];
                    half4 k3 = tk_h4[(j + 3u) * 32u + lane];
                    float4 v0 = float4(tv_h4[(j + 0u) * 32u + lane]);
                    float4 v1 = float4(tv_h4[(j + 1u) * 32u + lane]);
                    float4 v2 = float4(tv_h4[(j + 2u) * 32u + lane]);
                    float4 v3 = float4(tv_h4[(j + 3u) * 32u + lane]);
                    #pragma clang loop unroll(full)
                    for (uint qh = 0; qh < QH; ++qh) {
                        float s0 = simd_sum(float(dot(qv[qh], k0)));
                        float s1 = simd_sum(float(dot(qv[qh], k1)));
                        float s2 = simd_sum(float(dot(qv[qh], k2)));
                        float s3 = simd_sum(float(dot(qv[qh], k3)));
                        float mt = max(max(s0, s1), max(s2, s3));
                        float mn = max(best[qh], mt);
                        float alpha = (best[qh] == -INFINITY) ? 0.0f : exp2(best[qh] - mn);
                        float p0 = exp2(s0 - mn), p1 = exp2(s1 - mn), p2 = exp2(s2 - mn), p3 = exp2(s3 - mn);
                        best[qh] = mn;
                        sum[qh] = sum[qh] * alpha + ((p0 + p1) + (p2 + p3));
                        acc[qh] = fma(p3, v3, fma(p2, v2, fma(p1, v1, fma(p0, v0, acc[qh] * alpha))));
                    }
                }
            }
            for (; j < n_tile; ++j) {
                if (!all_valid && (ctx_lo + tile_base + j < my_min_pos)) continue;
                half4 kv = tk_h4[j * 32u + lane];
                float4 vv = float4(tv_h4[j * 32u + lane]);
                #pragma clang loop unroll(full)
                for (uint qh = 0; qh < QH; ++qh) {
                    float sc = simd_sum(float(dot(qv[qh], kv)));
                    float mn = max(best[qh], sc);
                    float alpha = (best[qh] == -INFINITY) ? 0.0f : exp2(best[qh] - mn);
                    float p = exp2(sc - mn);
                    best[qh] = mn;
                    sum[qh] = sum[qh] * alpha + p;
                    acc[qh] = fma(p, vv, acc[qh] * alpha);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sp + 1u == s.splits) {
        if (sg < s.block_len) {
            rms_rope_head_tg_128(pk + ulong(sg) * kv_dim + kv_h * 128u,
                                 tg_tmp + sg * 128u, k_norm, s.total_ctx + sg, s.eps, s.theta, 1.0f, lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < s.block_len) {
            uint blk_count = s.causal ? (sg + 1u) : s.block_len;
            for (uint bi = 0; bi < blk_count; ++bi) {
                half4 kv = half4(reinterpret_cast<threadgroup const float4 *>(tg_tmp + bi * 128u)[lane]);
                float4 vv = reinterpret_cast<device const float4 *>(pv + ulong(bi) * kv_dim + kv_h * 128u)[lane];
                #pragma clang loop unroll(full)
                for (uint qh = 0; qh < QH; ++qh) {
                    float sc = simd_sum(float(dot(qv[qh], kv)));
                    float mn = max(best[qh], sc);
                    float alpha = (best[qh] == -INFINITY) ? 0.0f : exp2(best[qh] - mn);
                    float p = exp2(sc - mn);
                    best[qh] = mn;
                    sum[qh] = sum[qh] * alpha + p;
                    acc[qh] = fma(p, vv, acc[qh] * alpha);
                }
            }
        }
    }

    if (sg < s.block_len) {
        #pragma clang loop unroll(full)
        for (uint qh = 0; qh < QH; ++qh) {
            ulong idx = (ulong(h0 + qh) * s.block_len + sg) * s.splits + sp;
            reinterpret_cast<device float4 *>(partial_o + idx * 128u)[lane] = acc[qh];
            if (lane == 0) {
                partial_ml[idx] = float2(isfinite(best[qh]) ? (best[qh] * kLn2) : -INFINITY, sum[qh]);
            }
        }
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
// Metal 4.1 NAX 2x-rate split-K draft attention for hd==128, (nq/nk)==4, block_len<=8 (32 queries = exact BM=32!).
// Direct device-half 64-key NAX Q@K^T + P@V with zero KV SRAM staging (12.5 KB total SRAM -> 2-3 TGs/core).
kernel void dflash_attn_128_nax_split(device const float *q [[buffer(0)]],
                                      device const half *kv_cache [[buffer(1)]],
                                      device const float *pk [[buffer(2)]],
                                      device const float *pv [[buffer(3)]],
                                      device float *partial_o [[buffer(4)]],
                                      device const ushort *q_norm [[buffer(5)]],
                                      device const ushort *k_norm [[buffer(6)]],
                                      constant DFlashAttnShape &s [[buffer(7)]],
                                      device float2 *partial_ml [[buffer(8)]],
                                      uint2 pos [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = 32, BK = 64, BD = 128, NSG = 4;
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    uint kv_h = pos.x;
    uint sp = pos.y;
    if (kv_h >= s.nk || sp >= s.splits || s.block_len > 8u) return;
    uint h0 = kv_h * 4u;
    uint kv_dim = s.nk * 128u;
    float scale = rsqrt(128.0f) * kLog2E;
    bool pow2_cap = (s.ring_cap & (s.ring_cap - 1u)) == 0u;
    uint cap_mask = s.ring_cap - 1u;

    threadgroup half tg_q[BM * BD];    // 8 KB
    threadgroup half tg_sp[BM * BK];   // 4 KB (reused as 4x128 float scratch for RMS+RoPE, then in-place S -> P!)
    threadgroup float tg_scale_o[BM];  // 128 B -> 12.1 KB total (2-3 TGs/core!)

    threadgroup float *tg_tmp = reinterpret_cast<threadgroup float *>(tg_sp);
    threadgroup half4 *tg_q4 = reinterpret_cast<threadgroup half4 *>(tg_q);
    for (uint b = sg; b < 8u; b += 4u) {
        if (b < s.block_len) {
            uint q_pos = s.total_ctx + b;
            #pragma clang loop unroll(full)
            for (uint qh = 0u; qh < 4u; ++qh) {
                rms_rope_head_tg_128(q + ulong(b) * s.nq * 128u + (h0 + qh) * 128u,
                                     tg_tmp + sg * 128u, q_norm, q_pos, s.eps, s.theta, scale, lane);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                uint r = b * 4u + qh;
                tg_q4[r * 32u + lane] = half4(reinterpret_cast<threadgroup const float4 *>(tg_tmp + sg * 128u)[lane]);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint qh = 0u; qh < 4u; ++qh) {
                uint r = b * 4u + qh;
                tg_q4[r * 32u + lane] = half4(0.0h);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float my_m[8], my_l[8];
    uint my_min_pos[8];
    uint total_q = s.block_len * 4u;
    #pragma clang loop unroll(full)
    for (uint ri = 0u; ri < 8u; ++ri) {
        uint r = sg + ri * 4u;
        uint b = r >> 2;
        my_m[ri] = -INFINITY;
        my_l[ri] = 0.0f;
        my_min_pos[ri] = max((s.total_ctx + b + 1u > s.window) ? (s.total_ctx + b + 1u - s.window) : 0u, s.ctx_min_valid);
    }

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        BM, BK, BD, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        BM, BD, BK, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<NSG>> op_qk;
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<NSG>> op_pv;

    device half *k_base = const_cast<device half *>(kv_cache) + ulong(kv_h) * 128ul;
    device half *v_base = const_cast<device half *>(kv_cache) + (ulong(s.ring_cap) * s.nk + ulong(kv_h)) * 128ul;
    int kv_row_stride = int(kv_dim);
    auto tQ  = tensor<threadgroup half, extents<int, BD, BM>, tensor_inline>(tg_q, extents<int, BD, BM>());
    auto tSP = tensor<threadgroup half, extents<int, BK, BM>, tensor_inline>(tg_sp, extents<int, BK, BM>());
    auto tKd0 = tensor<device half, dextents<int, 2>, tensor_inline>(k_base, dextents<int, 2>(BD, BK), array<int, 2>{1, kv_row_stride});
    auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tKd0), half>();
    auto o_acc = op_pv.template get_destination_cooperative_tensor<decltype(tSP), decltype(tKd0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
        if (o_acc.is_valid_element(i)) o_acc[i] = 0.0f;
    }

    uint min_pos0 = (s.total_ctx + 1u > s.window) ? (s.total_ctx + 1u - s.window) : 0u;
    uint ctx_lo = min(max(min_pos0, s.ctx_min_valid), s.total_ctx);
    uint ctx_count = s.total_ctx - ctx_lo;
    uint c_chunk = (ctx_count + s.splits - 1u) / s.splits;
    uint c_start = sp * c_chunk;
    uint c_end = min(ctx_count, c_start + c_chunk);

    for (uint kb = c_start; kb < c_end; ) {
        uint kpos0 = ctx_lo + kb;
        uint slot0 = pow2_cap ? (kpos0 & cap_mask) : (kpos0 % s.ring_cap);
        uint n_k = min(uint(BK), min(c_end - kb, s.ring_cap - slot0));

        auto tKd = tensor<device half, dextents<int, 2>, tensor_inline>(
            k_base + ulong(slot0) * ulong(kv_row_stride), dextents<int, 2>(BD, int(n_k)), array<int, 2>{1, kv_row_stride});
        op_qk.run(tQ, tKd, s_acc);
        s_acc.store(tSP);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint ka = kpos0 + lane;
        uint kb2 = kpos0 + lane + 32u;
        #pragma clang loop unroll(full)
        for (uint ri = 0u; ri < 8u; ++ri) {
            uint r = sg + ri * 4u;
            bool valid = (r < total_q);
            uint mpos = my_min_pos[ri];
            bool va = valid && (lane < n_k) && (ka >= mpos);
            bool vb = valid && (lane + 32u < n_k) && (kb2 >= mpos);
            float sa = va ? float(tg_sp[r * 64u + lane]) : -INFINITY;
            float sb = vb ? float(tg_sp[r * 64u + lane + 32u]) : -INFINITY;
            float m_tile = simd_max(max(sa, sb));
            float m_old = my_m[ri];
            float m_new = max(m_old, m_tile);
            float alpha = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);
            float pa = (va && isfinite(m_new)) ? exp2(sa - m_new) : 0.0f;
            float pb = (vb && isfinite(m_new)) ? exp2(sb - m_new) : 0.0f;
            float l_tile = simd_sum(pa + pb);
            my_m[ri] = m_new;
            my_l[ri] = my_l[ri] * alpha + l_tile;
            tg_sp[r * 64u + lane] = half(pa);
            tg_sp[r * 64u + lane + 32u] = half(pb);
            if (lane == 0u) tg_scale_o[r] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
            if (o_acc.is_valid_element(i)) o_acc[i] *= tg_scale_o[o_acc.get_multidimensional_index(i)[1]];
        }
        auto tVd = tensor<device half, dextents<int, 2>, tensor_inline>(
            v_base + ulong(slot0) * ulong(kv_row_stride), dextents<int, 2>(BD, int(n_k)), array<int, 2>{1, kv_row_stride});
        op_pv.run(tSP, tVd, o_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        kb += n_k;
    }

    if (sp + 1u == s.splits) {
        // Active block keys (<= 8 tokens): stage normalized+RoPE'd K into first 2 KB of tg_sp (half[8][128]),
        // use second 2 KB as float scratch (4x128) then tg_pf[32][8] (1 KB).
        threadgroup half4 *tg_kb4 = reinterpret_cast<threadgroup half4 *>(tg_sp);
        threadgroup float *tg_kscr = reinterpret_cast<threadgroup float *>(tg_sp + 1024u);
        for (uint b = sg; b < s.block_len; b += 4u) {
            rms_rope_head_tg_128(pk + ulong(b) * kv_dim + kv_h * 128u,
                                 tg_kscr + sg * 128u, k_norm, s.total_ctx + b, s.eps, s.theta, 1.0f, lane);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            tg_kb4[b * 32u + lane] = half4(reinterpret_cast<threadgroup const float4 *>(tg_kscr + sg * 128u)[lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float *tg_pf = tg_kscr; // 32 * 8 floats = 1 KB
        #pragma clang loop unroll(full)
        for (uint ri = 0u; ri < 8u; ++ri) {
            uint r = sg + ri * 4u;
            bool valid = (r < total_q);
            uint b = r >> 2;
            uint blk_count = s.causal ? (b + 1u) : s.block_len;
            float scs[8];
            float m_tile = -INFINITY;
            if (valid) {
                half4 qv = tg_q4[r * 32u + lane];
                for (uint bi = 0u; bi < blk_count; ++bi) {
                    float sc = simd_sum(float(dot(qv, tg_kb4[bi * 32u + lane])));
                    scs[bi] = sc;
                    m_tile = max(m_tile, sc);
                }
            }
            float m_old = my_m[ri];
            float m_new = max(m_old, m_tile);
            float alpha = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);
            float l_add = 0.0f;
            if (lane == 0u) tg_scale_o[r] = alpha;
            for (uint bi = 0u; bi < s.block_len; ++bi) {
                float pw = (valid && bi < blk_count && isfinite(m_new)) ? exp2(scs[bi] - m_new) : 0.0f;
                l_add += pw;
                if (lane == 0u) tg_pf[r * 8u + bi] = pw;
            }
            my_m[ri] = m_new;
            my_l[ri] = my_l[ri] * alpha + l_add;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
            if (o_acc.is_valid_element(i)) {
                auto coord = o_acc.get_multidimensional_index(i);
                uint d = uint(coord[0]);
                uint r = uint(coord[1]);
                if (r < total_q) {
                    float sum_v = o_acc[i] * tg_scale_o[r];
                    for (uint bi = 0u; bi < s.block_len; ++bi) {
                        float pw = tg_pf[r * 8u + bi];
                        if (pw != 0.0f) {
                            sum_v = fma(pw, pv[ulong(bi) * kv_dim + kv_h * 128u + d], sum_v);
                        }
                    }
                    o_acc[i] = sum_v;
                }
            }
        }
    }

    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint ri = 0u; ri < 8u; ++ri) {
            uint r = sg + ri * 4u;
            if (r < total_q) {
                uint b = r >> 2;
                uint qh = r & 3u;
                ulong idx = (ulong(h0 + qh) * s.block_len + b) * s.splits + sp;
                partial_ml[idx] = float2(isfinite(my_m[ri]) ? (my_m[ri] * kLn2) : -INFINITY, my_l[ri]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
        if (o_acc.is_valid_element(i)) {
            auto coord = o_acc.get_multidimensional_index(i);
            uint d = uint(coord[0]);
            uint r = uint(coord[1]);
            if (r < total_q) {
                uint b = r >> 2;
                uint qh = r & 3u;
                ulong idx = (ulong(h0 + qh) * s.block_len + b) * s.splits + sp;
                partial_o[idx * 128ul + d] = o_acc[i];
            }
        }
    }
}
#endif

kernel void dflash_attn_128_blk_reduce(device const float *partial_o [[buffer(0)]],
                                       device const float2 *partial_ml [[buffer(1)]],
                                       device uchar *out_raw [[buffer(2)]],
                                       constant DFlashAttnShape &s [[buffer(3)]],
                                       uint2 pos [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    uint h = pos.x, b = pos.y;
    ulong base_idx = (ulong(h) * s.block_len + b) * s.splits;
    float top = -INFINITY;
    for (uint sp = 0; sp < s.splits; ++sp) {
        top = max(top, partial_ml[base_idx + sp].x);
    }
    float total = 0.0f, value = 0.0f;
    if (top > -INFINITY) {
        for (uint sp = 0; sp < s.splits; ++sp) {
            float2 ml = partial_ml[base_idx + sp];
            if (ml.x > -INFINITY) {
                float w = exp(ml.x - top);
                total += ml.y * w;
                value += partial_o[(base_idx + sp) * 128u + tid] * w;
            }
        }
    }
    float res = total > 0.0f ? (value / total) : 0.0f;
    ulong oidx = ulong(b) * s.nq * 128u + h * 128u + tid;
    if (s.out_f16) reinterpret_cast<device half *>(out_raw)[oidx] = half(res);
    else reinterpret_cast<device float *>(out_raw)[oidx] = res;
}

struct TopKEntry {
    float val;
    uint id;
};

struct TopKShape {
    uint vocab, tiles, k, prefix, tail_start;
};

// Exact single-pass top-K (K <= 16) in SIMD registers (zero SRAM, zero barriers).
// Lowest ID wins ties. Lanes 0..k-1 hold the sorted top-k entries.
inline void simd_topk_insert(thread float &my_val, thread uint &my_id, uint k, uint lane, float val, uint id) {
    bool gt = (lane < k) && (val > my_val || (val == my_val && id < my_id));
    uint pos = simd_min(gt ? lane : k);
    if (pos >= k) return;
    float prev_v = simd_shuffle_up(my_val, 1);
    uint prev_i = simd_shuffle_up(my_id, 1);
    if (lane == pos) {
        my_val = val;
        my_id = id;
    } else if (lane > pos && lane < k) {
        my_val = prev_v;
        my_id = prev_i;
    }
}

kernel void dflash_topk_tiles(device const float *logits [[buffer(0)]],
                              device TopKEntry *out [[buffer(1)]],
                              device atomic_uint *invalid [[buffer(2)]],
                              constant TopKShape &s [[buffer(3)]],
                              device const float *tail_logits [[buffer(4)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    uint tile = group.x * 4 + sg;
    if (tile >= s.tiles) return;
    uint row = group.y;
    device const float *src;
    uint start, end, id_base;
    if (s.prefix > 0) {
        uint prefix_tiles = s.tiles - 1;
        if (tile < prefix_tiles) {
            uint per = (s.prefix + prefix_tiles - 1) / prefix_tiles;
            start = tile * per;
            end = min(start + per, s.prefix);
            src = logits + ulong(row) * s.prefix;
            id_base = 0;
        } else {
            uint tail_len = s.vocab - s.tail_start;
            start = 0;
            end = tail_len;
            src = tail_logits + ulong(row) * tail_len;
            id_base = s.tail_start;
        }
    } else {
        uint per = (s.vocab + s.tiles - 1) / s.tiles;
        start = tile * per;
        end = min(start + per, s.vocab);
        src = logits + ulong(row) * s.vocab;
        id_base = 0;
    }

    float my_val = -INFINITY;
    uint my_id = s.vocab;
    float thresh = -INFINITY;
    uint thresh_id = s.vocab;
    bool bad = false;
    ushort last_lane = ushort(s.k - 1);

    for (uint base = start; base < end; base += 32) {
        uint local_id = base + lane;
        uint id = id_base + local_id;
        float v = local_id < end ? src[local_id] : -INFINITY;
        bool ok = local_id < end && isfinite(v);
        if (local_id < end && !ok) bad = true;
        bool cand = ok && (v > thresh || (v == thresh && id < thresh_id));
        while (simd_any(cand)) {
            float peak = simd_max(cand ? v : -INFINITY);
            uint win = simd_min((cand && v == peak) ? lane : 32u);
            simd_topk_insert(my_val, my_id, s.k, lane, peak, id_base + base + win);
            thresh = simd_shuffle(my_val, last_lane);
            thresh_id = simd_shuffle(my_id, last_lane);
            if (lane == win) cand = false;
            else cand = cand && (v > thresh || (v == thresh && id < thresh_id));
        }
    }
    if (simd_any(bad) && lane == 0) atomic_store_explicit(invalid, 1u, memory_order_relaxed);
    if (lane < s.k) {
        out[(ulong(row) * s.tiles + tile) * s.k + lane] = {my_val, my_id};
    }
}

kernel void dflash_topk_merge(device const TopKEntry *tiles [[buffer(0)]],
                              device TopKEntry *out [[buffer(1)]],
                              constant TopKShape &s [[buffer(2)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup TopKEntry partials[64];
    uint total = s.tiles * s.k;
    device const TopKEntry *src = tiles + ulong(row) * total;

    float my_val = -INFINITY;
    uint my_id = s.vocab;
    float thresh = -INFINITY;
    uint thresh_id = s.vocab;
    ushort last_lane = ushort(s.k - 1);

    for (uint base = sg * 32; base < total; base += 128) {
        uint idx = base + lane;
        TopKEntry e = idx < total ? src[idx] : TopKEntry{-INFINITY, s.vocab};
        bool ok = idx < total && e.id < s.vocab;
        bool cand = ok && (e.val > thresh || (e.val == thresh && e.id < thresh_id));
        while (simd_any(cand)) {
            float peak = simd_max(cand ? e.val : -INFINITY);
            uint win_id = simd_min((cand && e.val == peak) ? e.id : s.vocab);
            uint win_lane = simd_min((cand && e.val == peak && e.id == win_id) ? lane : 32u);
            simd_topk_insert(my_val, my_id, s.k, lane, peak, win_id);
            thresh = simd_shuffle(my_val, last_lane);
            thresh_id = simd_shuffle(my_id, last_lane);
            if (lane == win_lane) cand = false;
            else cand = cand && (e.val > thresh || (e.val == thresh && e.id < thresh_id));
        }
    }
    if (lane < s.k) partials[sg * 16 + lane] = {my_val, my_id};
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        my_val = -INFINITY;
        my_id = s.vocab;
        thresh = -INFINITY;
        thresh_id = s.vocab;
        for (uint g = 0; g < 4; ++g) {
            bool ok = lane < s.k && partials[g * 16 + lane].id < s.vocab;
            TopKEntry e = ok ? partials[g * 16 + lane] : TopKEntry{-INFINITY, s.vocab};
            bool cand = ok && (e.val > thresh || (e.val == thresh && e.id < thresh_id));
            while (simd_any(cand)) {
                float peak = simd_max(cand ? e.val : -INFINITY);
                uint win_id = simd_min((cand && e.val == peak) ? e.id : s.vocab);
                uint win_lane = simd_min((cand && e.val == peak && e.id == win_id) ? lane : 32u);
                simd_topk_insert(my_val, my_id, s.k, lane, peak, win_id);
                thresh = simd_shuffle(my_val, last_lane);
                thresh_id = simd_shuffle(my_id, last_lane);
                if (lane == win_lane) cand = false;
                else cand = cand && (e.val > thresh || (e.val == thresh && e.id < thresh_id));
            }
        }
        if (lane < s.k) out[ulong(row) * s.k + lane] = {my_val, my_id};
    }
}
