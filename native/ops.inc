// ============================================================================
// Modular, Model-Agnostic Metal Ops Command Tape (`native/ops.inc`)
// Single-command-buffer graph executor shared by Inkling-2/Mini and future models.
// Reuses existing Metal 4.1 NAX, Metal 3.2 SGMM, and 4-row SIMD GEMM kernels.
// ============================================================================

typedef struct {
    void *buf;
    uint64_t off;
} OpsBuf;

typedef struct {
    uint32_t count;
    uint32_t dim;
    uint32_t has_gamma;
    uint32_t has_resid;
    float eps;
    float norm_offset;
} OpsNormParams;

typedef struct {
    uint32_t count;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t has_scale;
    uint32_t base_pos;
    float threshold;
    float eps;
    float log_floor;
    float log_alpha;
} OpsL2ClipParams;

typedef struct {
    uint32_t count;
    uint32_t channels;
    uint32_t n_heads;
    uint32_t has_resid;
    float inv_scale;
} OpsConvParams;

typedef struct {
    uint32_t count;
    uint32_t dim;
    uint32_t n_blocks;
    uint32_t has_partial;
    uint32_t n_queries;
    uint32_t normalize_values;
    uint32_t pre_normalized;
    float eps;
} OpsAttnResParams;

typedef struct {
    uint32_t count;
    uint32_t base_pos;
    uint32_t nq;
    uint32_t nk;
    uint32_t head_dim;
    uint32_t kv_cap;
    uint32_t sliding;
    uint32_t d_rel;
    uint32_t rel_extent;
    uint32_t has_sink;
    uint32_t has_gate;
    uint32_t kv_int8;
    float scale;
    uint32_t splits;
    float k_clip_thresh;
    float v_norm_eps;
} OpsAttnParams;

typedef struct {
    uint32_t count;
    uint32_t n_experts;
    uint32_t top_k;
    uint32_t use_sigmoid;
    uint32_t has_bias;
    float route_scale;
} OpsRouteParams;

typedef struct {
    uint32_t count;
    uint32_t top_k;
    uint32_t hidden;
    uint32_t inter;
    uint32_t fmt;
    uint32_t act_mode;
    float gate_cap;
    float up_cap;
    uint32_t n_experts;
    uint32_t fixed_buckets;
    uint32_t tile_m;
    uint32_t pad_m;
} OpsMoeParams;

typedef struct {
    uint32_t vocab;
    uint32_t unpadded_vocab;
    float softcap;
} OpsLogitParams;

enum {
    OpsOpRmsNorm          = 0,
    OpsOpPrepHalfSum      = 1,
    OpsOpProject          = 2,
    OpsOpL2ClipScale      = 3,
    OpsOpShortConv        = 4,
    OpsOpDynShortConv     = 5,
    OpsOpAttnResidual     = 6,
    OpsOpMessagePairNorm  = 7,
    OpsOpMessageGateApply = 8,
    OpsOpSigmoidGateMul   = 9,
    OpsOpKvWrite          = 10,
    OpsOpAttnFlash        = 11,
    OpsOpMoeRoute         = 12,
    OpsOpMoeRun           = 13,
    OpsOpCopyBuf          = 14,
    OpsOpLogitSoftcapGreedy = 15,
    OpsOpMessageGateProjApply = 16,
    OpsOpProjectMulti     = 17,
    OpsOpLmHeadGreedy     = 18,
};

typedef struct {
    uint32_t count;
    uint32_t cols;
    uint32_t n_projs;
    uint32_t total_tg_x;
    uint32_t rows[6];
    uint32_t tg_end[6];
    uint64_t w_addr[6];
    uint64_t s_addr[6];
    uint64_t b_addr[6];
    uint64_t y_addr[6];
} OpsMultiAff4Params;

typedef struct {
    uint32_t vocab;
    uint32_t unpadded_vocab;
    uint32_t cols;
    float softcap;
} OpsAff4GreedyParams;

typedef struct {
    uint32_t op;
    uint32_t flags;
    uint32_t count;
    uint32_t aux_u32;
    uint64_t bytes;
    OpsBuf b[12];
    Projection proj;
    union {
        OpsNormParams norm;
        OpsL2ClipParams l2clip;
        OpsConvParams conv;
        OpsAttnResParams attn_res;
        OpsAttnParams attn;
        OpsRouteParams route;
        OpsMoeParams moe;
        OpsLogitParams logit;
    } p;
} OpsCmd;

@interface EmlxOpsState : NSObject {
@public
    id<MTLComputePipelineState> copy_f32;
    id<MTLComputePipelineState> copy_u8;
    id<MTLComputePipelineState> dense_bf16_smallk;
    id<MTLComputePipelineState> dense_bf16_decode_k4;
    id<MTLComputePipelineState> dense_bf16_gemm_tiled;
    id<MTLComputePipelineState> dense_bf16_gemm_nax;
    id<MTLComputePipelineState> affine4_multi_decode;
    id<MTLComputePipelineState> affine4_greedy_head;
    id<MTLComputePipelineState> rms_norm;
    id<MTLComputePipelineState> l2_clip_scale;
    id<MTLComputePipelineState> short_conv;
    id<MTLComputePipelineState> short_conv_par;
    id<MTLComputePipelineState> short_conv_state;
    id<MTLComputePipelineState> dyn_short_conv;
    id<MTLComputePipelineState> dyn_short_conv_par;
    id<MTLComputePipelineState> attn_residual;
    id<MTLComputePipelineState> msg_pair_norm;
    id<MTLComputePipelineState> msg_gate_apply;
    id<MTLComputePipelineState> msg_gate_proj_apply;
    id<MTLComputePipelineState> sigmoid_gate_mul;
    id<MTLComputePipelineState> kv_write;
    id<MTLComputePipelineState> attn_flash;
    id<MTLComputePipelineState> attn_flash_tiled;
    id<MTLComputePipelineState> attn_flash_nax;
    id<MTLComputePipelineState> attn_split_decode;
    id<MTLComputePipelineState> attn_split_reduce;
    id<MTLComputePipelineState> moe_route;
    id<MTLComputePipelineState> moe_gate_up_act;
    id<MTLComputePipelineState> moe_down_combine;
    id<MTLComputePipelineState> moe_down_combine_par;
    id<MTLComputePipelineState> moe_build_buckets;
    id<MTLComputePipelineState> moe_gather_x;
    id<MTLComputePipelineState> moe_grouped_gate_up;
    id<MTLComputePipelineState> moe_grouped_down;
    id<MTLComputePipelineState> moe_grouped_gate_up_nax;
    id<MTLComputePipelineState> moe_grouped_down_nax;
    id<MTLComputePipelineState> moe_slot_reduce;
    id<MTLComputePipelineState> logit_softcap_greedy;
    id<MTLComputePipelineState> f32_to_half_sum;
    id<MTLComputePipelineState> prefill_u4_nax;
    id<MTLComputePipelineState> prefill_q8_nax;
    id<MTLComputePipelineState> prefill_u4_nax_128x64;
    id<MTLComputePipelineState> prefill_q8_nax_128x64;
    id<MTLComputePipelineState> prefill_dense_gemm;
}
@end
@implementation EmlxOpsState
@end

static EmlxOpsState *ops_ensure_pipelines(EmlxLinear *linear, char *error, size_t capacity) {
    if (linear->ops) return (EmlxOpsState *)linear->ops;
    id<MTLDevice> dev = linear->queue.device;
    // Prefer fast-math library (MTLMathModeFast -> hardware SFU exp/tanh + Metal 4.1 NAX)
    // with automatic fallback to linear->library on older toolchains.
    id<MTLLibrary> lib = linear->nax_library ?: linear->library;
    id<MTLLibrary> fast = lib;
    EmlxOpsState *st = [EmlxOpsState new];
    if (!st || !lib) {
        report(error, capacity, @"Could not initialize Metal ops state");
        return nil;
    }
    NSError *err = nil;
    NSString *names[] = {
        @"ops_copy_f32", @"ops_copy_u8",
        @"ops_dense_bf16_smallk", @"ops_dense_bf16_decode_k4", @"ops_dense_bf16_gemm_tiled",
        @"ops_affine4_multi_decode", @"ops_affine4_greedy_head",
        @"ops_rms_norm", @"ops_l2_clip_scale",
        @"ops_short_conv", @"ops_short_conv_par", @"ops_short_conv_state",
        @"ops_dyn_short_conv", @"ops_dyn_short_conv_par",
        @"ops_attn_residual", @"ops_message_pair_norm", @"ops_message_gate_apply", @"ops_message_gate_proj_apply",
        @"ops_sigmoid_gate_mul", @"ops_kv_write", @"ops_attn_flash", @"ops_attn_flash_tiled",
        @"ops_attn_split_decode", @"ops_attn_split_reduce",
        @"ops_moe_route", @"ops_moe_gate_up_act", @"ops_moe_down_combine", @"ops_moe_down_combine_par",
        @"ops_moe_build_buckets", @"ops_moe_grouped_gate_up", @"ops_moe_grouped_down", @"ops_moe_slot_reduce",
        @"ops_logit_softcap_greedy", @"prefill_f32_to_half_sum", @"prefill_dense_gemm"
    };
    id<MTLComputePipelineState> __strong *dsts[] = {
        &st->copy_f32, &st->copy_u8,
        &st->dense_bf16_smallk, &st->dense_bf16_decode_k4, &st->dense_bf16_gemm_tiled,
        &st->affine4_multi_decode, &st->affine4_greedy_head,
        &st->rms_norm, &st->l2_clip_scale,
        &st->short_conv, &st->short_conv_par, &st->short_conv_state,
        &st->dyn_short_conv, &st->dyn_short_conv_par,
        &st->attn_residual, &st->msg_pair_norm, &st->msg_gate_apply, &st->msg_gate_proj_apply,
        &st->sigmoid_gate_mul, &st->kv_write, &st->attn_flash, &st->attn_flash_tiled,
        &st->attn_split_decode, &st->attn_split_reduce,
        &st->moe_route, &st->moe_gate_up_act, &st->moe_down_combine, &st->moe_down_combine_par,
        &st->moe_build_buckets, &st->moe_grouped_gate_up, &st->moe_grouped_down, &st->moe_slot_reduce,
        &st->logit_softcap_greedy, &st->f32_to_half_sum, &st->prefill_dense_gemm
    };
    for (size_t i = 0; i < sizeof(names) / sizeof(*names); ++i) {
        id<MTLFunction> fn = [lib newFunctionWithName:names[i]];
        if (!fn) {
            report(error, capacity, [NSString stringWithFormat:@"Missing ops Metal kernel %@", names[i]]);
            return nil;
        }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            report(error, capacity, err.localizedDescription ?: @"Ops pipeline creation failed");
            return nil;
        }
        *dsts[i] = pso;
    }
    id<MTLFunction> fnU4 = [fast newFunctionWithName:@"prefill_u4_nax"];
    if (fnU4) st->prefill_u4_nax = [dev newComputePipelineStateWithFunction:fnU4 error:nil];
    id<MTLFunction> fnQ8 = [fast newFunctionWithName:@"prefill_q8_nax"];
    if (fnQ8) st->prefill_q8_nax = [dev newComputePipelineStateWithFunction:fnQ8 error:nil];
    id<MTLFunction> fnU4L = [fast newFunctionWithName:@"prefill_u4_nax_128x64"];
    if (fnU4L) st->prefill_u4_nax_128x64 = [dev newComputePipelineStateWithFunction:fnU4L error:nil];
    id<MTLFunction> fnQ8L = [fast newFunctionWithName:@"prefill_q8_nax_128x64"];
    if (fnQ8L) st->prefill_q8_nax_128x64 = [dev newComputePipelineStateWithFunction:fnQ8L error:nil];
    if (linear->has_native_nax) {
        id<MTLFunction> fnBfNax = [fast newFunctionWithName:@"ops_dense_bf16_gemm_nax"];
        if (fnBfNax) st->dense_bf16_gemm_nax = [dev newComputePipelineStateWithFunction:fnBfNax error:nil];
        id<MTLFunction> fnMgx = [fast newFunctionWithName:@"ops_moe_gather_x"];
        if (fnMgx) st->moe_gather_x = [dev newComputePipelineStateWithFunction:fnMgx error:nil];
        id<MTLFunction> fnMgu = [fast newFunctionWithName:@"ops_moe_grouped_gate_up_nax"];
        if (fnMgu) st->moe_grouped_gate_up_nax = [dev newComputePipelineStateWithFunction:fnMgu error:nil];
        id<MTLFunction> fnMdn = [fast newFunctionWithName:@"ops_moe_grouped_down_nax"];
        if (fnMdn) st->moe_grouped_down_nax = [dev newComputePipelineStateWithFunction:fnMdn error:nil];
        id<MTLFunction> fnAfn = [fast newFunctionWithName:@"ops_attn_flash_nax"];
        if (fnAfn) st->attn_flash_nax = [dev newComputePipelineStateWithFunction:fnAfn error:nil];
    }
    linear->ops = st;
    return st;
}

static inline id<MTLBuffer> ops_buf(OpsBuf b) {
    return b.buf ? (__bridge id<MTLBuffer>)b.buf : nil;
}

// Universal projection encoder shared across all models: handles all 12 QuantFormats,
// MLX affine 3/4/5/6/8-bit, and dense F32/F16/BF16 across decode (M=1..8) and prefill (M>8).
static bool ops_encode_proj(EmlxLinear *linear, EmlxOpsState *st, id<MTLComputeCommandEncoder> enc,
                            const Projection *job, id<MTLBuffer> x_f32, size_t x_f32_off,
                            id<MTLBuffer> x_h, size_t x_h_off,
                            id<MTLBuffer> x_sum, size_t x_sum_off,
                            id<MTLBuffer> y_buf, size_t y_off, size_t count, bool use_nax) {
    if (!job->packed || !x_f32 || !y_buf || count == 0) return false;
    if (job->layout.quant_fmt != 0u) {
        uint32_t qfmt = job->layout.quant_fmt - 1u;
        id<MTLBuffer> wb = (__bridge id<MTLBuffer>)job->packed;
        uint32_t x_f16 = (use_nax && x_h) ? 1u : 0u;
        id<MTLBuffer> xb = x_f16 ? x_h : x_f32;
        size_t xo = x_f16 ? x_h_off : x_f32_off;
        size_t need = quant_work_bytes_needed((uint32_t)count, (uint32_t)job->rows, job->layout.cols);
        id<MTLBuffer> work = quant_ensure_scratch(linear, need);
        return encode_quant_matmul(linear, enc, qfmt, x_f16, 0u,
                                   xb, xo, wb, job->packed_offset,
                                   y_buf, y_off,
                                   job->layout.cols, (uint32_t)job->rows, (uint32_t)count,
                                   job->layout.tensor_scale,
                                   work, 0, work ? work.length : 0, 0u);
    }
    id<MTLBuffer> wb = nil;
    size_t w_off = 0, s_off = 0, b_off = 0;
    if (!m5_bind_proj_direct(job, &wb, &w_off, &s_off, &b_off)) return false;
    Layout s = job->layout;
    if (s.bits == 0u) {
        if (s.format == 2u && (s.cols & 3u) == 0u) {
            struct { uint32_t count, rows, cols, pad; } dp = {(uint32_t)count, (uint32_t)job->rows, s.cols, 0u};
            if (count <= 4u && s.cols <= 128u && st->dense_bf16_smallk) {
                [enc setComputePipelineState:st->dense_bf16_smallk];
                [enc setBuffer:x_f32 offset:x_f32_off atIndex:0];
                [enc setBuffer:wb offset:w_off atIndex:1];
                [enc setBuffer:y_buf offset:y_off atIndex:2];
                [enc setBytes:&dp length:sizeof(dp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((job->rows + 7u) / 8u, count, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return true;
            }
            if (count <= 4u && job->rows <= 512u && s.cols >= 512u && (s.cols & 15u) == 0u && st->dense_bf16_decode_k4) {
                [enc setComputePipelineState:st->dense_bf16_decode_k4];
                [enc setBuffer:x_f32 offset:x_f32_off atIndex:0];
                [enc setBuffer:wb offset:w_off atIndex:1];
                [enc setBuffer:y_buf offset:y_off atIndex:2];
                [enc setBytes:&dp length:sizeof(dp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(job->rows, count, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return true;
            }
            if (count >= 16u && (s.cols % 32u) == 0u && st->dense_bf16_gemm_nax) {
                [enc setComputePipelineState:st->dense_bf16_gemm_nax];
                [enc setBuffer:x_f32 offset:x_f32_off atIndex:0];
                [enc setBuffer:wb offset:w_off atIndex:1];
                [enc setBuffer:y_buf offset:y_off atIndex:2];
                [enc setBytes:&dp length:sizeof(dp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((job->rows + 63u) / 64u, (count + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return true;
            }
            if (count >= 4u && st->dense_bf16_gemm_tiled) {
                [enc setComputePipelineState:st->dense_bf16_gemm_tiled];
                [enc setBuffer:x_f32 offset:x_f32_off atIndex:0];
                [enc setBuffer:wb offset:w_off atIndex:1];
                [enc setBuffer:y_buf offset:y_off atIndex:2];
                [enc setBytes:&dp length:sizeof(dp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((job->rows + 3u) / 4u, (count + 7u) / 8u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return true;
            }
        }
        if (count >= 4u && st->prefill_dense_gemm) {
            PrefillGemmParams gp = {(uint32_t)count, (uint32_t)job->rows, s.cols, s.format};
            [enc setComputePipelineState:st->prefill_dense_gemm];
            [enc setBuffer:x_f32 offset:x_f32_off atIndex:0];
            [enc setBuffer:wb offset:w_off atIndex:1];
            [enc setBuffer:y_buf offset:y_off atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(job->rows, count, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            return true;
        }
        s.lane_tile = (uint32_t)job->rows;
        [enc setComputePipelineState:linear->pipelines[Dense]];
        [enc setBuffer:x_f32 offset:x_f32_off atIndex:0];
        [enc setBuffer:wb offset:w_off atIndex:1];
        [enc setBuffer:y_buf offset:y_off atIndex:2];
        [enc setBytes:&s length:sizeof(s) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(job->rows, count, 1)
            threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
        return true;
    }

    bool u4_g64 = (s.bits == 4u && s.group == 64u && s.format == 2u && (s.cols % 64u) == 0u);
    bool u8_g64 = (s.bits == 8u && s.group == 64u && s.format == 2u && (s.cols % 64u) == 0u);
    bool u3_g64 = (s.bits == 3u && s.group == 64u && s.format == 2u && (s.cols % 256u) == 0u);
    if (!use_nax && count <= 4u && u4_g64 && s.cols <= 4096u && job->rows > 0u &&
        st->affine4_multi_decode != nil && wb.gpuAddress != 0 && y_buf.gpuAddress != 0) {
        OpsMultiAff4Params mp = {0};
        mp.count = (uint32_t)count;
        mp.cols = s.cols;
        mp.n_projs = 1u;
        mp.rows[0] = (uint32_t)job->rows;
        mp.tg_end[0] = ((uint32_t)job->rows + 7u) / 8u;
        mp.total_tg_x = mp.tg_end[0];
        mp.w_addr[0] = wb.gpuAddress + w_off;
        mp.s_addr[0] = wb.gpuAddress + s_off;
        mp.b_addr[0] = wb.gpuAddress + b_off;
        mp.y_addr[0] = y_buf.gpuAddress + y_off;
        [enc useResource:wb usage:MTLResourceUsageRead];
        [enc useResource:y_buf usage:MTLResourceUsageWrite];
        [enc setComputePipelineState:st->affine4_multi_decode];
        [enc setBuffer:x_f32 offset:x_f32_off atIndex:0];
        [enc setBytes:&mp length:sizeof(mp) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(mp.total_tg_x, count, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }
    if (use_nax && x_h && x_sum && (u4_g64 || u8_g64)) {
        id<MTLComputePipelineState> nax_big = u4_g64 ? st->prefill_u4_nax_128x64 : st->prefill_q8_nax_128x64;
        if (count >= 96u && nax_big) {
            PrefillGemmParams gp = {(uint32_t)count, (uint32_t)job->rows, s.cols, s.format};
            [enc setComputePipelineState:nax_big];
            [enc setBuffer:x_h offset:x_h_off atIndex:0];
            [enc setBuffer:x_sum offset:x_sum_off atIndex:1];
            [enc setBuffer:wb offset:w_off atIndex:2];
            [enc setBuffer:wb offset:s_off atIndex:3];
            [enc setBuffer:wb offset:b_off atIndex:4];
            [enc setBuffer:y_buf offset:y_off atIndex:5];
            [enc setBytes:&gp length:sizeof(gp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((job->rows + 63u) / 64u, (count + 127u) / 128u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return true;
        }
        id<MTLComputePipelineState> nax_pso = u4_g64 ? st->prefill_u4_nax : st->prefill_q8_nax;
        if (nax_pso) {
            PrefillGemmParams gp = {(uint32_t)count, (uint32_t)job->rows, s.cols, s.format};
            [enc setComputePipelineState:nax_pso];
            [enc setBuffer:x_h offset:x_h_off atIndex:0];
            [enc setBuffer:x_sum offset:x_sum_off atIndex:1];
            [enc setBuffer:wb offset:w_off atIndex:2];
            [enc setBuffer:wb offset:s_off atIndex:3];
            [enc setBuffer:wb offset:b_off atIndex:4];
            [enc setBuffer:y_buf offset:y_off atIndex:5];
            [enc setBytes:&gp length:sizeof(gp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((job->rows + 63u) / 64u, (count + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return true;
        }
    }
    bool u4_lanes = (u4_g64 && (s.cols % 256u) == 0u);
    bool u8_lanes = (u8_g64 && (s.cols % 256u) == 0u);
    s.lane_tile = (uint32_t)job->rows;
    [enc setBuffer:x_f32 offset:x_f32_off atIndex:0];
    [enc setBuffer:wb offset:w_off atIndex:1];
    [enc setBuffer:y_buf offset:y_off atIndex:2];
    [enc setBytes:&s length:sizeof(s) atIndex:3];
    [enc setBuffer:wb offset:s_off atIndex:4];
    [enc setBuffer:wb offset:b_off atIndex:5];
    if (!u4_lanes && !u8_lanes && !u3_g64) {
        id<MTLComputePipelineState> pso = linear->pipelines[Affine];
        [enc setComputePipelineState:pso];
        size_t threads = (job->rows > 512 && pso.maxTotalThreadsPerThreadgroup >= 128) ? 128 : SimdWidth;
        [enc dispatchThreads:MTLSizeMake(job->rows * SimdWidth, count, 1)
       threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return true;
    }
    for (size_t done = 0; done < count;) {
        size_t left = count - done;
        size_t tile = MIN(left, (size_t)8);
        size_t groups = left / tile;
        size_t row_div = 1;
        id<MTLComputePipelineState> pso = nil;
        if (u4_lanes) {
            bool pairs = (job->rows >= 1024 && (job->rows % 2u) == 0u);
            bool quads = (pairs && tile >= 2 && job->rows > 32768 && (job->rows % 4u) == 0u);
            pso = linear->pipelines[quads ? (AffineQuads + (tile - 1))
                                          : ((pairs ? AffinePairs : AffineLanes) + (tile - 1))];
            row_div = quads ? 4 : (pairs ? 2 : 1);
        } else if (u8_lanes) {
            bool bpairs = (job->rows >= 512 && (job->rows % 2u) == 0u);
            pso = linear->pipelines[(bpairs ? AffineBytePairs : AffineByte) + (tile - 1)];
            row_div = bpairs ? 2 : 1;
        } else {
            bool q3pairs = (job->rows >= 256 && (job->rows % 2u) == 0u);
            pso = linear->pipelines[(q3pairs ? Affine3BitPairs : Affine3Bit) + (tile - 1)];
            row_div = q3pairs ? 2 : 1;
        }
        [enc setComputePipelineState:pso];
        if (done) {
            [enc setBufferOffset:x_f32_off + done * s.cols * sizeof(float) atIndex:0];
            [enc setBufferOffset:y_off + done * job->rows * sizeof(float) atIndex:2];
        }
        [enc dispatchThreads:MTLSizeMake((job->rows / row_div) * SimdWidth, groups, 1)
       threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
        done += groups * tile;
    }
    return true;
}

void *emlx_ops_buf_new(void *handle, size_t bytes, bool shared) {
    if (!handle) return NULL;
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        size_t sz = bytes < 256 ? 256 : bytes;
        MTLResourceOptions opts = shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
        id<MTLBuffer> buf = [linear->queue.device newBufferWithLength:sz options:opts];
        if (!buf) return NULL;
        if (shared) memset(buf.contents, 0, sz);
        return (__bridge_retained void *)buf;
    }
}

void *emlx_ops_buf_contents(void *buf_handle) {
    if (!buf_handle) return NULL;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buf_handle;
    return buf.contents;
}

uint64_t emlx_ops_buf_gpu_address(void *buf_handle) {
    if (!buf_handle) return 0;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buf_handle;
    return (uint64_t)buf.gpuAddress;
}

void emlx_ops_buf_zero(void *handle, void *buf_handle, size_t bytes) {
    if (!handle || !buf_handle || bytes == 0) return;
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buf_handle;
        size_t len = MIN(bytes, buf.length);
        if (buf.storageMode == MTLStorageModeShared) {
            memset(buf.contents, 0, len);
            return;
        }
        id<MTLCommandBuffer> cb = sync_command_buffer(linear->queue);
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit fillBuffer:buf range:NSMakeRange(0, len) value:0];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

void emlx_ops_buf_zero_many(void *handle, void *const *bufs, const size_t *bytes, size_t count) {
    if (!handle || !bufs || !bytes || count == 0) return;
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        id<MTLCommandBuffer> cb = nil;
        id<MTLBlitCommandEncoder> blit = nil;
        for (size_t i = 0; i < count; ++i) {
            if (!bufs[i] || bytes[i] == 0) continue;
            id<MTLBuffer> buf = (__bridge id<MTLBuffer>)bufs[i];
            size_t len = MIN(bytes[i], buf.length);
            if (buf.storageMode == MTLStorageModeShared) {
                memset(buf.contents, 0, len);
            } else {
                if (!cb) {
                    cb = sync_command_buffer(linear->queue);
                    blit = [cb blitCommandEncoder];
                }
                [blit fillBuffer:buf range:NSMakeRange(0, len) value:0];
            }
        }
        if (blit) {
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }
}

void emlx_ops_buf_release(void *buf_handle) {
    if (!buf_handle) return;
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)buf_handle;
        mtl4_untrack_buffer(buf);
    }
}

typedef struct {
    void *written[64];
    size_t n_written;
    void *read[64];
    size_t n_read;
    size_t barriers;
} OpsHazardTracker;

static inline bool ops_hz_has(void *const *arr, size_t n, void *p) {
    if (!p) return false;
    for (size_t i = 0; i < n; ++i) {
        if (arr[i] == p) return true;
    }
    return false;
}

static inline bool ops_hz_add(void **arr, size_t *n, void *p) {
    if (!p) return true;
    for (size_t i = 0; i < *n; ++i) {
        if (arr[i] == p) return true;
    }
    if (*n >= 64u) return false;
    arr[(*n)++] = p;
    return true;
}

static inline void ops_hz_barrier(OpsHazardTracker *hz, id<MTLComputeCommandEncoder> enc) {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    hz->n_written = 0;
    hz->n_read = 0;
    ++hz->barriers;
}

// Conservative buffer-level RAW / WAR / WAW dependency tracker: automatically lets
// independent ops (e.g. Q/K/V/R/Gate/Sink projections, 3x MessageControllers,
// k/v short-convs, 4x L2-clips) execute concurrently on GPU while inserting exact
// dispatch barriers ONLY when a real buffer dependency exists!
static void ops_hz_before_cmd(OpsHazardTracker *hz, id<MTLComputeCommandEncoder> enc,
                              const OpsCmd *c, const Projection *extra_projs, size_t extra_count,
                              bool use_concurrent) {
    if (!use_concurrent) return;
    void *ins[12];
    void *outs[12];
    size_t ni = 0, no = 0;
    bool force = false;
    #define HZ_IN(idx)  do { if (c->b[idx].buf && ni < 12u) ins[ni++] = c->b[idx].buf; } while (0)
    #define HZ_OUT(idx) do { if (c->b[idx].buf && no < 12u) outs[no++] = c->b[idx].buf; } while (0)
    switch (c->op) {
        case OpsOpCopyBuf:
            HZ_IN(0); HZ_OUT(1);
            break;
        case OpsOpRmsNorm:
            HZ_IN(0);
            if (c->p.norm.has_resid) { HZ_IN(1); HZ_OUT(1); }
            if (c->p.norm.has_gamma) HZ_IN(2);
            HZ_OUT(3);
            break;
        case OpsOpPrepHalfSum:
            HZ_IN(0); HZ_OUT(1); HZ_OUT(2);
            break;
        case OpsOpProject:
            HZ_IN(0);
            if (c->flags != 0u && c->count >= 16u) { HZ_IN(1); HZ_IN(2); }
            HZ_OUT(3);
            // Native quant matmul can reuse shared linear->quant_scratch for Split-K / act-quant.
            if (c->proj.layout.quant_fmt != 0u && c->count >= 8u) force = true;
            break;
        case OpsOpProjectMulti: {
            uint32_t np = c->aux_u32 & 0xFFu;
            uint32_t start_idx = c->aux_u32 >> 8;
            if (np > 6u) np = 6u;
            HZ_IN(0);
            if (c->flags != 0u && c->count >= 16u) { HZ_IN(1); HZ_IN(2); }
            for (uint32_t k = 0u; k < np; ++k) {
                HZ_OUT(3u + k);
                if (c->count >= 8u && extra_projs && (size_t)start_idx + k < extra_count &&
                    extra_projs[start_idx + k].layout.quant_fmt != 0u) {
                    force = true;
                }
            }
            break;
        }
        case OpsOpL2ClipScale:
            HZ_IN(0); HZ_OUT(0);
            if (c->p.l2clip.has_scale) HZ_IN(1);
            break;
        case OpsOpShortConv:
            HZ_IN(0); HZ_IN(1); HZ_IN(2); HZ_OUT(2);
            if (c->p.conv.has_resid) HZ_IN(3);
            HZ_OUT(4);
            break;
        case OpsOpDynShortConv:
            HZ_IN(0); HZ_IN(1); HZ_IN(2); HZ_IN(3); HZ_OUT(3); HZ_OUT(4);
            break;
        case OpsOpAttnResidual:
            HZ_IN(0);
            if (c->p.attn_res.has_partial) HZ_IN(1);
            HZ_IN(2); HZ_OUT(3);
            break;
        case OpsOpMessagePairNorm:
            HZ_IN(0); HZ_IN(1); HZ_OUT(2);
            break;
        case OpsOpMessageGateApply:
            HZ_IN(0); HZ_IN(1); HZ_IN(2); HZ_IN(3); HZ_OUT(4);
            break;
        case OpsOpMessageGateProjApply:
            HZ_IN(0); HZ_IN(1); HZ_IN(2); HZ_IN(3); HZ_IN(4); HZ_OUT(5);
            break;
        case OpsOpSigmoidGateMul:
            HZ_IN(0); HZ_OUT(0); HZ_IN(1);
            break;
        case OpsOpKvWrite:
            HZ_IN(0); HZ_IN(1); HZ_OUT(2); HZ_OUT(3);
            if (c->p.attn.kv_int8) { HZ_OUT(4); HZ_OUT(5); }
            break;
        case OpsOpAttnFlash:
            for (uint32_t k = 0u; k <= 8u; ++k) HZ_IN(k);
            HZ_OUT(9); HZ_OUT(10); HZ_OUT(11);
            break;
        case OpsOpMoeRoute:
            HZ_IN(0);
            if (c->p.route.has_bias) HZ_IN(1);
            HZ_OUT(2); HZ_OUT(3);
            break;
        case OpsOpMoeRun:
            HZ_IN(0); HZ_IN(1); HZ_IN(2); HZ_IN(3); HZ_IN(7); HZ_IN(8); HZ_IN(9);
            HZ_OUT(4); HZ_OUT(5); HZ_OUT(6);
            if (c->b[9].buf && c->p.moe.fixed_buckets == 0u && c->aux_u32 > 0u) {
                HZ_OUT(7); HZ_OUT(8); HZ_OUT(9);
            }
            break;
        case OpsOpLogitSoftcapGreedy:
            HZ_IN(0); HZ_OUT(0); HZ_OUT(1); HZ_OUT(2);
            break;
        case OpsOpLmHeadGreedy:
            HZ_IN(0); HZ_OUT(1); HZ_OUT(2); HZ_OUT(3);
            break;
        default:
            force = true;
            break;
    }
    #undef HZ_IN
    #undef HZ_OUT

    bool need_bar = force;
    if (!need_bar) {
        for (size_t i = 0; i < ni; ++i) {
            if (ops_hz_has(hz->written, hz->n_written, ins[i])) { need_bar = true; break; }
        }
    }
    if (!need_bar) {
        for (size_t i = 0; i < no; ++i) {
            if (ops_hz_has(hz->written, hz->n_written, outs[i]) ||
                ops_hz_has(hz->read, hz->n_read, outs[i])) {
                need_bar = true;
                break;
            }
        }
    }
    if (need_bar && (hz->n_written > 0 || hz->n_read > 0)) {
        ops_hz_barrier(hz, enc);
    }
    bool ok = true;
    for (size_t i = 0; i < ni; ++i) ok &= ops_hz_add(hz->read, &hz->n_read, ins[i]);
    for (size_t i = 0; i < no; ++i) ok &= ops_hz_add(hz->written, &hz->n_written, outs[i]);
    if (!ok) {
        ops_hz_barrier(hz, enc);
        for (size_t i = 0; i < ni; ++i) (void)ops_hz_add(hz->read, &hz->n_read, ins[i]);
        for (size_t i = 0; i < no; ++i) (void)ops_hz_add(hz->written, &hz->n_written, outs[i]);
    }
}

bool emlx_ops_execute(void *handle, const OpsCmd *cmds, size_t cmd_count,
                      const Projection *extra_projs, size_t extra_count,
                      void *const *slabs, size_t slab_count,
                      char *error, size_t capacity) {
    if (!handle) {
        report(error, capacity, @"Null Metal handle in emlx_ops_execute");
        return false;
    }
    if (cmd_count == 0) return true;
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        EmlxOpsState *st = ops_ensure_pipelines(linear, error, capacity);
        if (!st) return false;

        static int ops_prof = -1;
        if (ops_prof < 0) {
            const char *e = getenv("EMLX_OPS_PROFILE");
            ops_prof = e ? atoi(e) : 0;
        }
        static int ops_no_mtl4 = -1;
        if (ops_no_mtl4 < 0) {
            ops_no_mtl4 = (getenv("EMLX_OPS_NO_MTL4") != NULL) ? 1 : 0;
        }
        bool step_prof = false;
        static int prof_dec_seen = 0;
        static int prof_pf_seen = 0;
        if (ops_prof == 2 && cmd_count >= 100) {
            uint32_t tok_n = (cmds[0].op == OpsOpRmsNorm) ? cmds[0].p.norm.count : 0u;
            if (tok_n == 1u) {
                if (++prof_dec_seen == 5) step_prof = true;
            } else if (tok_n >= 512u) {
                if (++prof_pf_seen == 1) step_prof = true;
            }
        }
        double prof_gpu_ms[24] = {0};
        uint32_t prof_cnt[24] = {0};

        bool use_mtl4 = false;
        id<MTLCommandBuffer> cb = nil;
        id<MTLComputeCommandEncoder> enc = nil;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        EmlxMtl4State *m4 = NULL;
        if (!step_prof && !ops_no_mtl4 && linear->mtl4) {
            if (@available(macOS 26.0, *)) {
                m4 = (EmlxMtl4State *)linear->mtl4;
                if (cmd_count * 512u < m4->u_cap) {
                    mtl4_drain_repair(m4);
                    m4->u_cursor = 0;
                    m4->overflow = false;
                    if (mtl4_begin_cb(m4, 0)) {
                        enc = (id<MTLComputeCommandEncoder>)m4->enc_adapter;
                        use_mtl4 = true;
                    }
                }
            }
        }
#endif
        if (!use_mtl4 && !step_prof) {
            cb = sync_command_buffer(linear->queue);
            if (!cb) {
                report(error, capacity, @"Could not create Metal command buffer");
                return false;
            }
            enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!enc) {
                enc = [cb computeCommandEncoder];
            }
            if (!enc) {
                report(error, capacity, @"Could not create Metal compute encoder");
                return false;
            }
        }

        if (!step_prof && slab_count > 0) {
            for (size_t i = 0; i < slab_count; ++i) {
                if (slabs[i]) {
                    [enc useResource:(__bridge id<MTLResource>)slabs[i] usage:MTLResourceUsageRead];
                }
            }
        }
        bool is_conc = (!step_prof && enc.dispatchType == MTLDispatchTypeConcurrent);
        OpsHazardTracker hz = {0};

        for (size_t ci = 0; ci < cmd_count; ++ci) {
            const OpsCmd *c = &cmds[ci];
            if (step_prof) {
                cb = sync_command_buffer(linear->queue);
                enc = [cb computeCommandEncoder];
                for (size_t i = 0; i < slab_count; ++i) {
                    if (slabs[i]) [enc useResource:(__bridge id<MTLResource>)slabs[i] usage:MTLResourceUsageRead];
                }
            } else {
                ops_hz_before_cmd(&hz, enc, c, extra_projs, extra_count, is_conc);
            }

            switch (c->op) {
                case OpsOpCopyBuf: {
                    id<MTLBuffer> src = ops_buf(c->b[0]);
                    id<MTLBuffer> dst = ops_buf(c->b[1]);
                    if (!src || !dst) {
                        [enc endEncoding];
                        report(error, capacity, @"OpsCopyBuf missing buffer");
                        return false;
                    }
                    if (c->bytes == 0u) break;
                    if ((c->bytes & 15u) == 0u && (c->b[0].off & 15u) == 0u && (c->b[1].off & 15u) == 0u) {
                        uint32_t n4 = (uint32_t)(c->bytes >> 4);
                        [enc setComputePipelineState:st->copy_f32];
                        [enc setBuffer:src offset:c->b[0].off atIndex:0];
                        [enc setBuffer:dst offset:c->b[1].off atIndex:1];
                        [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(n4, 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)n4), 1, 1)];
                    } else {
                        uint32_t nb = (uint32_t)c->bytes;
                        [enc setComputePipelineState:st->copy_u8];
                        [enc setBuffer:src offset:c->b[0].off atIndex:0];
                        [enc setBuffer:dst offset:c->b[1].off atIndex:1];
                        [enc setBytes:&nb length:sizeof(nb) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(nb, 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)nb), 1, 1)];
                    }
                    break;
                }
                case OpsOpRmsNorm: {
                    id<MTLBuffer> x = ops_buf(c->b[0]);
                    id<MTLBuffer> resid = ops_buf(c->b[1]) ?: x;
                    id<MTLBuffer> gamma = ops_buf(c->b[2]) ?: x;
                    id<MTLBuffer> out = ops_buf(c->b[3]);
                    [enc setComputePipelineState:st->rms_norm];
                    [enc setBuffer:x offset:c->b[0].off atIndex:0];
                    [enc setBuffer:resid offset:c->b[1].buf ? c->b[1].off : 0 atIndex:1];
                    [enc setBuffer:gamma offset:c->b[2].buf ? c->b[2].off : 0 atIndex:2];
                    [enc setBuffer:out offset:c->b[3].off atIndex:3];
                    [enc setBytes:&c->p.norm length:sizeof(c->p.norm) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(c->p.norm.count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    break;
                }
                case OpsOpPrepHalfSum: {
                    id<MTLBuffer> x = ops_buf(c->b[0]);
                    id<MTLBuffer> xh = ops_buf(c->b[1]);
                    id<MTLBuffer> xs = ops_buf(c->b[2]);
                    uint32_t m = c->count;
                    uint32_t cols = c->aux_u32;
                    uint32_t G = cols / 64u;
                    struct { uint32_t m, cols; } hp = {m, cols};
                    [enc setComputePipelineState:st->f32_to_half_sum];
                    [enc setBuffer:x offset:c->b[0].off atIndex:0];
                    [enc setBuffer:xh offset:c->b[1].off atIndex:1];
                    [enc setBuffer:xs offset:c->b[2].off atIndex:2];
                    [enc setBytes:&hp length:sizeof(hp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(G, m, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    break;
                }
                case OpsOpProject: {
                    id<MTLBuffer> xf = ops_buf(c->b[0]);
                    id<MTLBuffer> xh = ops_buf(c->b[1]);
                    id<MTLBuffer> xs = ops_buf(c->b[2]);
                    id<MTLBuffer> y  = ops_buf(c->b[3]);
                    bool use_nax = (c->flags != 0u) && (c->count >= 16u);
                    if (!ops_encode_proj(linear, st, enc, &c->proj,
                                         xf, c->b[0].off, xh, c->b[1].off, xs, c->b[2].off,
                                         y, c->b[3].off, c->count, use_nax)) {
                        [enc endEncoding];
                        report(error, capacity, @"OpsProject dispatch failed");
                        return false;
                    }
                    break;
                }
                case OpsOpProjectMulti: {
                    uint32_t np = c->aux_u32 & 0xFFu;
                    uint32_t start_idx = c->aux_u32 >> 8;
                    if (np == 0u || np > 6u || !extra_projs || (size_t)start_idx + np > extra_count) {
                        [enc endEncoding];
                        report(error, capacity, @"OpsProjectMulti invalid projection slice");
                        return false;
                    }
                    id<MTLBuffer> xf = ops_buf(c->b[0]);
                    id<MTLBuffer> xh = ops_buf(c->b[1]);
                    id<MTLBuffer> xs = ops_buf(c->b[2]);
                    bool use_nax = (c->flags != 0u) && (c->count >= 16u);

                    // Fast fused decode kernel when all projections are Affine 4-bit g64 (cols <= 4096, count <= 4):
                    // stages `x` ONCE into threadgroup half SRAM across all projections in ONE single launch!
                    bool can_fuse = (!use_nax && c->count <= 4u && st->affine4_multi_decode != nil && xf != nil);
                    OpsMultiAff4Params mp = {0};
                    id<MTLBuffer> wbufs[6] = {nil};
                    id<MTLBuffer> ybufs[6] = {nil};
                    if (can_fuse) {
                        uint32_t cols0 = extra_projs[start_idx].layout.cols;
                        if (cols0 == 0u || cols0 > 4096u || (cols0 & 63u) != 0u) can_fuse = false;
                        mp.count = c->count;
                        mp.cols = cols0;
                        mp.n_projs = np;
                        uint32_t tg_acc = 0u;
                        for (uint32_t k = 0u; k < np && can_fuse; ++k) {
                            const Projection *pj = &extra_projs[start_idx + k];
                            id<MTLBuffer> wb = nil;
                            size_t w_off = 0, s_off = 0, b_off = 0;
                            id<MTLBuffer> yb = ops_buf(c->b[3u + k]);
                            if (!yb || pj->layout.quant_fmt != 0u || pj->layout.bits != 4u ||
                                pj->layout.group != 64u || pj->layout.format != 2u ||
                                pj->layout.cols != cols0 || pj->rows == 0u ||
                                !m5_bind_proj_direct(pj, &wb, &w_off, &s_off, &b_off) ||
                                wb.gpuAddress == 0 || yb.gpuAddress == 0) {
                                can_fuse = false;
                                break;
                            }
                            wbufs[k] = wb;
                            ybufs[k] = yb;
                            mp.rows[k] = (uint32_t)pj->rows;
                            tg_acc += ((uint32_t)pj->rows + 7u) / 8u;
                            mp.tg_end[k] = tg_acc;
                            mp.w_addr[k] = wb.gpuAddress + w_off;
                            mp.s_addr[k] = wb.gpuAddress + s_off;
                            mp.b_addr[k] = wb.gpuAddress + b_off;
                            mp.y_addr[k] = yb.gpuAddress + c->b[3u + k].off;
                        }
                        mp.total_tg_x = tg_acc;
                        if (tg_acc == 0u) can_fuse = false;
                    }
                    if (can_fuse) {
                        for (uint32_t k = 0u; k < np; ++k) {
                            [enc useResource:wbufs[k] usage:MTLResourceUsageRead];
                            [enc useResource:ybufs[k] usage:MTLResourceUsageWrite];
                        }
                        [enc setComputePipelineState:st->affine4_multi_decode];
                        [enc setBuffer:xf offset:c->b[0].off atIndex:0];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:1];
                        [enc dispatchThreadgroups:MTLSizeMake(mp.total_tg_x, c->count, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        // Prefill / mixed-format path: all projections share input and write distinct outputs,
                        // so affine/dense projections execute concurrently with zero inter-projection barriers;
                        // native quant_fmt >= 8 tokens reuse quant_scratch so serialize only when needed.
                        bool prev_quant_scratch = false;
                        for (uint32_t k = 0u; k < np; ++k) {
                            const Projection *pj = &extra_projs[start_idx + k];
                            bool uses_qscratch = (pj->layout.quant_fmt != 0u && c->count >= 8u);
                            if (is_conc && uses_qscratch && prev_quant_scratch) {
                                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            }
                            id<MTLBuffer> yb = ops_buf(c->b[3u + k]);
                            if (!ops_encode_proj(linear, st, enc, pj,
                                                 xf, c->b[0].off, xh, c->b[1].off, xs, c->b[2].off,
                                                 yb, c->b[3u + k].off, c->count, use_nax)) {
                                [enc endEncoding];
                                report(error, capacity, @"OpsProjectMulti fallback dispatch failed");
                                return false;
                            }
                            if (uses_qscratch) prev_quant_scratch = true;
                        }
                    }
                    break;
                }
                case OpsOpL2ClipScale: {
                    id<MTLBuffer> buf = ops_buf(c->b[0]);
                    id<MTLBuffer> sc = ops_buf(c->b[1]) ?: buf;
                    [enc setComputePipelineState:st->l2_clip_scale];
                    [enc setBuffer:buf offset:c->b[0].off atIndex:0];
                    [enc setBuffer:sc offset:c->b[1].buf ? c->b[1].off : 0 atIndex:1];
                    [enc setBytes:&c->p.l2clip length:sizeof(c->p.l2clip) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(c->p.l2clip.n_heads, c->p.l2clip.count, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    break;
                }
                case OpsOpShortConv: {
                    id<MTLBuffer> x = ops_buf(c->b[0]);
                    id<MTLBuffer> w = ops_buf(c->b[1]);
                    id<MTLBuffer> s = ops_buf(c->b[2]);
                    id<MTLBuffer> r = ops_buf(c->b[3]) ?: x;
                    id<MTLBuffer> o = ops_buf(c->b[4]);
                    if (c->p.conv.count >= 16u && st->short_conv_par && st->short_conv_state) {
                        [enc setComputePipelineState:st->short_conv_par];
                        [enc setBuffer:x offset:c->b[0].off atIndex:0];
                        [enc setBuffer:w offset:c->b[1].off atIndex:1];
                        [enc setBuffer:s offset:c->b[2].off atIndex:2];
                        [enc setBuffer:r offset:c->b[3].buf ? c->b[3].off : 0 atIndex:3];
                        [enc setBuffer:o offset:c->b[4].off atIndex:4];
                        [enc setBytes:&c->p.conv length:sizeof(c->p.conv) atIndex:5];
                        [enc dispatchThreads:MTLSizeMake(c->p.conv.channels, c->p.conv.count, 1)
                       threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)c->p.conv.channels), 1, 1)];
                        if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        [enc setComputePipelineState:st->short_conv_state];
                        [enc setBuffer:x offset:c->b[0].off atIndex:0];
                        [enc setBuffer:s offset:c->b[2].off atIndex:1];
                        [enc setBytes:&c->p.conv length:sizeof(c->p.conv) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(c->p.conv.channels, 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)c->p.conv.channels), 1, 1)];
                    } else {
                        [enc setComputePipelineState:st->short_conv];
                        [enc setBuffer:x offset:c->b[0].off atIndex:0];
                        [enc setBuffer:w offset:c->b[1].off atIndex:1];
                        [enc setBuffer:s offset:c->b[2].off atIndex:2];
                        [enc setBuffer:r offset:c->b[3].buf ? c->b[3].off : 0 atIndex:3];
                        [enc setBuffer:o offset:c->b[4].off atIndex:4];
                        [enc setBytes:&c->p.conv length:sizeof(c->p.conv) atIndex:5];
                        [enc dispatchThreads:MTLSizeMake(c->p.conv.channels, 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)c->p.conv.channels), 1, 1)];
                    }
                    break;
                }
                case OpsOpDynShortConv: {
                    id<MTLBuffer> x = ops_buf(c->b[0]);
                    id<MTLBuffer> sw = ops_buf(c->b[1]);
                    id<MTLBuffer> dw = ops_buf(c->b[2]);
                    id<MTLBuffer> s = ops_buf(c->b[3]);
                    id<MTLBuffer> o = ops_buf(c->b[4]);
                    if (c->p.conv.count >= 16u && st->dyn_short_conv_par && st->short_conv_state) {
                        [enc setComputePipelineState:st->dyn_short_conv_par];
                        [enc setBuffer:x offset:c->b[0].off atIndex:0];
                        [enc setBuffer:sw offset:c->b[1].off atIndex:1];
                        [enc setBuffer:dw offset:c->b[2].off atIndex:2];
                        [enc setBuffer:s offset:c->b[3].off atIndex:3];
                        [enc setBuffer:o offset:c->b[4].off atIndex:4];
                        [enc setBytes:&c->p.conv length:sizeof(c->p.conv) atIndex:5];
                        [enc dispatchThreads:MTLSizeMake(c->p.conv.channels, c->p.conv.count, 1)
                       threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)c->p.conv.channels), 1, 1)];
                        if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        [enc setComputePipelineState:st->short_conv_state];
                        [enc setBuffer:x offset:c->b[0].off atIndex:0];
                        [enc setBuffer:s offset:c->b[3].off atIndex:1];
                        [enc setBytes:&c->p.conv length:sizeof(c->p.conv) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(c->p.conv.channels, 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)c->p.conv.channels), 1, 1)];
                    } else {
                        [enc setComputePipelineState:st->dyn_short_conv];
                        [enc setBuffer:x offset:c->b[0].off atIndex:0];
                        [enc setBuffer:sw offset:c->b[1].off atIndex:1];
                        [enc setBuffer:dw offset:c->b[2].off atIndex:2];
                        [enc setBuffer:s offset:c->b[3].off atIndex:3];
                        [enc setBuffer:o offset:c->b[4].off atIndex:4];
                        [enc setBytes:&c->p.conv length:sizeof(c->p.conv) atIndex:5];
                        [enc dispatchThreads:MTLSizeMake(c->p.conv.channels, 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)c->p.conv.channels), 1, 1)];
                    }
                    break;
                }
                case OpsOpAttnResidual: {
                    id<MTLBuffer> blks = ops_buf(c->b[0]);
                    id<MTLBuffer> part = ops_buf(c->b[1]) ?: blks;
                    id<MTLBuffer> q    = ops_buf(c->b[2]);
                    id<MTLBuffer> out  = ops_buf(c->b[3]);
                    [enc setComputePipelineState:st->attn_residual];
                    [enc setBuffer:blks offset:c->b[0].off atIndex:0];
                    [enc setBuffer:part offset:c->b[1].buf ? c->b[1].off : 0 atIndex:1];
                    [enc setBuffer:q offset:c->b[2].off atIndex:2];
                    [enc setBuffer:out offset:c->b[3].off atIndex:3];
                    [enc setBytes:&c->p.attn_res length:sizeof(c->p.attn_res) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(c->p.attn_res.count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    break;
                }
                case OpsOpMessagePairNorm: {
                    id<MTLBuffer> x = ops_buf(c->b[0]);
                    id<MTLBuffer> m = ops_buf(c->b[1]);
                    id<MTLBuffer> p = ops_buf(c->b[2]);
                    [enc setComputePipelineState:st->msg_pair_norm];
                    [enc setBuffer:x offset:c->b[0].off atIndex:0];
                    [enc setBuffer:m offset:c->b[1].off atIndex:1];
                    [enc setBuffer:p offset:c->b[2].off atIndex:2];
                    [enc setBytes:&c->p.norm length:sizeof(c->p.norm) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(c->p.norm.count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    break;
                }
                case OpsOpMessageGateApply: {
                    uint32_t total = c->count;
                    [enc setComputePipelineState:st->msg_gate_apply];
                    [enc setBuffer:ops_buf(c->b[0]) offset:c->b[0].off atIndex:0];
                    [enc setBuffer:ops_buf(c->b[1]) offset:c->b[1].off atIndex:1];
                    [enc setBuffer:ops_buf(c->b[2]) offset:c->b[2].off atIndex:2];
                    [enc setBuffer:ops_buf(c->b[3]) offset:c->b[3].off atIndex:3];
                    [enc setBuffer:ops_buf(c->b[4]) offset:c->b[4].off atIndex:4];
                    [enc setBytes:&total length:sizeof(total) atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(total, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)total), 1, 1)];
                    break;
                }
                case OpsOpSigmoidGateMul: {
                    uint32_t total = c->count;
                    [enc setComputePipelineState:st->sigmoid_gate_mul];
                    [enc setBuffer:ops_buf(c->b[0]) offset:c->b[0].off atIndex:0];
                    [enc setBuffer:ops_buf(c->b[1]) offset:c->b[1].off atIndex:1];
                    [enc setBytes:&total length:sizeof(total) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(total, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)total), 1, 1)];
                    break;
                }
                case OpsOpKvWrite: {
                    id<MTLBuffer> ki = ops_buf(c->b[0]);
                    id<MTLBuffer> vi = ops_buf(c->b[1]);
                    id<MTLBuffer> kc = ops_buf(c->b[2]);
                    id<MTLBuffer> vc = ops_buf(c->b[3]);
                    id<MTLBuffer> ks = ops_buf(c->b[4]) ?: kc;
                    id<MTLBuffer> vs = ops_buf(c->b[5]) ?: vc;
                    [enc setComputePipelineState:st->kv_write];
                    [enc setBuffer:ki offset:c->b[0].off atIndex:0];
                    [enc setBuffer:vi offset:c->b[1].off atIndex:1];
                    [enc setBuffer:kc offset:c->b[2].off atIndex:2];
                    [enc setBuffer:vc offset:c->b[3].off atIndex:3];
                    [enc setBuffer:ks offset:c->b[4].buf ? c->b[4].off : 0 atIndex:4];
                    [enc setBuffer:vs offset:c->b[5].buf ? c->b[5].off : 0 atIndex:5];
                    [enc setBytes:&c->p.attn length:sizeof(c->p.attn) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(c->p.attn.nk, c->p.attn.count, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    break;
                }
                case OpsOpAttnFlash: {
                    OpsAttnParams ap = c->p.attn;
                    id<MTLBuffer> qb = ops_buf(c->b[0]);
                    id<MTLBuffer> kc = ops_buf(c->b[1]);
                    id<MTLBuffer> vc = ops_buf(c->b[2]);
                    id<MTLBuffer> ks = ops_buf(c->b[3]) ?: kc;
                    id<MTLBuffer> vs = ops_buf(c->b[4]) ?: vc;
                    id<MTLBuffer> rq = ops_buf(c->b[5]) ?: qb;
                    id<MTLBuffer> rp = ops_buf(c->b[6]) ?: qb;
                    id<MTLBuffer> sk = ops_buf(c->b[7]) ?: qb;
                    id<MTLBuffer> gt = ops_buf(c->b[8]) ?: qb;
                    id<MTLBuffer> ob = ops_buf(c->b[9]);
                    id<MTLBuffer> pml = ops_buf(c->b[10]);
                    id<MTLBuffer> po  = ops_buf(c->b[11]);
                    uint32_t qend = ap.base_pos + ap.count;
                    uint32_t attend_len = (ap.sliding > 0u && qend > ap.sliding) ? ap.sliding : qend;
                    if (ap.count <= 8u && attend_len > 128u && ap.splits > 1u && pml && po) {
                        [enc setComputePipelineState:st->attn_split_decode];
                        [enc setBuffer:qb offset:c->b[0].off atIndex:0];
                        [enc setBuffer:kc offset:c->b[1].off atIndex:1];
                        [enc setBuffer:vc offset:c->b[2].off atIndex:2];
                        [enc setBuffer:ks offset:c->b[3].buf ? c->b[3].off : 0 atIndex:3];
                        [enc setBuffer:vs offset:c->b[4].buf ? c->b[4].off : 0 atIndex:4];
                        [enc setBuffer:rq offset:c->b[5].buf ? c->b[5].off : 0 atIndex:5];
                        [enc setBuffer:rp offset:c->b[6].buf ? c->b[6].off : 0 atIndex:6];
                        [enc setBuffer:pml offset:c->b[10].off atIndex:7];
                        [enc setBuffer:po offset:c->b[11].off atIndex:8];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:9];
                        uint32_t gqa = ap.nq / ap.nk;
                        bool grouped_kv = (gqa <= 8u && (ap.nq % ap.nk) == 0u);
                        [enc dispatchThreadgroups:MTLSizeMake(ap.splits, grouped_kv ? ap.nk : ap.nq, ap.count)
                            threadsPerThreadgroup:MTLSizeMake(grouped_kv ? (gqa * 32u) : 32u, 1, 1)];
                        if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                        [enc setComputePipelineState:st->attn_split_reduce];
                        [enc setBuffer:pml offset:c->b[10].off atIndex:0];
                        [enc setBuffer:po offset:c->b[11].off atIndex:1];
                        [enc setBuffer:sk offset:c->b[7].buf ? c->b[7].off : 0 atIndex:2];
                        [enc setBuffer:gt offset:c->b[8].buf ? c->b[8].off : 0 atIndex:3];
                        [enc setBuffer:ob offset:c->b[9].off atIndex:4];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(ap.nq, ap.count, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else if (ap.count >= 16u && (ap.head_dim == 64u || ap.head_dim == 128u) &&
                               ap.d_rel <= 16u && st->attn_flash_nax) {
                        uint32_t gqa = ap.nq / ap.nk;
                        uint32_t tiles = (ap.count * gqa + 31u) / 32u;
                        [enc setComputePipelineState:st->attn_flash_nax];
                        [enc setBuffer:qb offset:c->b[0].off atIndex:0];
                        [enc setBuffer:kc offset:c->b[1].off atIndex:1];
                        [enc setBuffer:vc offset:c->b[2].off atIndex:2];
                        [enc setBuffer:ks offset:c->b[3].buf ? c->b[3].off : 0 atIndex:3];
                        [enc setBuffer:vs offset:c->b[4].buf ? c->b[4].off : 0 atIndex:4];
                        [enc setBuffer:rq offset:c->b[5].buf ? c->b[5].off : 0 atIndex:5];
                        [enc setBuffer:rp offset:c->b[6].buf ? c->b[6].off : 0 atIndex:6];
                        [enc setBuffer:sk offset:c->b[7].buf ? c->b[7].off : 0 atIndex:7];
                        [enc setBuffer:gt offset:c->b[8].buf ? c->b[8].off : 0 atIndex:8];
                        [enc setBuffer:ob offset:c->b[9].off atIndex:9];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake(tiles, ap.nk, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else if (ap.count >= 4u && ap.head_dim <= 128u && (ap.head_dim & 3u) == 0u && st->attn_flash_tiled) {
                        uint32_t gqa = ap.nq / ap.nk;
                        uint32_t tiles = (ap.count * gqa + 15u) / 16u;
                        [enc setComputePipelineState:st->attn_flash_tiled];
                        [enc setBuffer:qb offset:c->b[0].off atIndex:0];
                        [enc setBuffer:kc offset:c->b[1].off atIndex:1];
                        [enc setBuffer:vc offset:c->b[2].off atIndex:2];
                        [enc setBuffer:ks offset:c->b[3].buf ? c->b[3].off : 0 atIndex:3];
                        [enc setBuffer:vs offset:c->b[4].buf ? c->b[4].off : 0 atIndex:4];
                        [enc setBuffer:rq offset:c->b[5].buf ? c->b[5].off : 0 atIndex:5];
                        [enc setBuffer:rp offset:c->b[6].buf ? c->b[6].off : 0 atIndex:6];
                        [enc setBuffer:sk offset:c->b[7].buf ? c->b[7].off : 0 atIndex:7];
                        [enc setBuffer:gt offset:c->b[8].buf ? c->b[8].off : 0 atIndex:8];
                        [enc setBuffer:ob offset:c->b[9].off atIndex:9];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake(tiles, ap.nk, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc setComputePipelineState:st->attn_flash];
                        [enc setBuffer:qb offset:c->b[0].off atIndex:0];
                        [enc setBuffer:kc offset:c->b[1].off atIndex:1];
                        [enc setBuffer:vc offset:c->b[2].off atIndex:2];
                        [enc setBuffer:ks offset:c->b[3].buf ? c->b[3].off : 0 atIndex:3];
                        [enc setBuffer:vs offset:c->b[4].buf ? c->b[4].off : 0 atIndex:4];
                        [enc setBuffer:rq offset:c->b[5].buf ? c->b[5].off : 0 atIndex:5];
                        [enc setBuffer:rp offset:c->b[6].buf ? c->b[6].off : 0 atIndex:6];
                        [enc setBuffer:sk offset:c->b[7].buf ? c->b[7].off : 0 atIndex:7];
                        [enc setBuffer:gt offset:c->b[8].buf ? c->b[8].off : 0 atIndex:8];
                        [enc setBuffer:ob offset:c->b[9].off atIndex:9];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:10];
                        uint32_t gqa = ap.nq / ap.nk;
                        bool grouped_kv = (gqa <= 8u && (ap.nq % ap.nk) == 0u);
                        [enc dispatchThreadgroups:MTLSizeMake(grouped_kv ? ap.nk : ap.nq, ap.count, 1)
                            threadsPerThreadgroup:MTLSizeMake(grouped_kv ? (gqa * 32u) : 32u, 1, 1)];
                    }
                    break;
                }
                case OpsOpMoeRoute: {
                    id<MTLBuffer> lg = ops_buf(c->b[0]);
                    id<MTLBuffer> bi = ops_buf(c->b[1]) ?: lg;
                    id<MTLBuffer> ids = ops_buf(c->b[2]);
                    id<MTLBuffer> wts = ops_buf(c->b[3]);
                    [enc setComputePipelineState:st->moe_route];
                    [enc setBuffer:lg offset:c->b[0].off atIndex:0];
                    [enc setBuffer:bi offset:c->b[1].buf ? c->b[1].off : 0 atIndex:1];
                    [enc setBuffer:ids offset:c->b[2].off atIndex:2];
                    [enc setBuffer:wts offset:c->b[3].off atIndex:3];
                    [enc setBytes:&c->p.route length:sizeof(c->p.route) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(c->p.route.count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    break;
                }
                case OpsOpMoeRun: {
                    OpsMoeParams mp = c->p.moe;
                    id<MTLBuffer> xb = ops_buf(c->b[0]);
                    id<MTLBuffer> ids = ops_buf(c->b[1]);
                    id<MTLBuffer> wts = ops_buf(c->b[2]);
                    id<MTLBuffer> pl = ops_buf(c->b[3]);
                    id<MTLBuffer> mid = ops_buf(c->b[4]);
                    id<MTLBuffer> sout = ops_buf(c->b[5]);
                    id<MTLBuffer> out = ops_buf(c->b[6]);
                    id<MTLBuffer> sslots = ops_buf(c->b[7]);
                    id<MTLBuffer> bkts = ops_buf(c->b[8]);
                    id<MTLBuffer> bmeta = ops_buf(c->b[9]);
                    uint32_t grid_buckets = c->aux_u32;
                    bool gpu_buckets = (bmeta != nil && mp.fixed_buckets == 0u && grid_buckets > 0u);
                    bool use_moe_nax = (st->moe_gather_x != nil &&
                                        st->moe_grouped_gate_up_nax != nil && st->moe_grouped_down_nax != nil
                                        && mp.count >= 16u && (mp.hidden % 64u) == 0u && (mp.inter % 64u) == 0u
                                        && mp.fmt <= 2u);
                    mp.tile_m = use_moe_nax ? 64u : 8u;
                    if (gpu_buckets && use_moe_nax) {
                        uint32_t n_slots = mp.count * mp.top_k;
                        uint32_t tight = mp.n_experts + n_slots / 64u + 1u;
                        if (tight < grid_buckets) grid_buckets = tight;
                    }
                    if (gpu_buckets && sslots && bkts && sout) {
                        [enc setComputePipelineState:st->moe_build_buckets];
                        [enc setBuffer:ids offset:c->b[1].off atIndex:0];
                        [enc setBuffer:sslots offset:c->b[7].off atIndex:1];
                        [enc setBuffer:bkts offset:c->b[8].off atIndex:2];
                        [enc setBuffer:bmeta offset:c->b[9].off atIndex:3];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                    if (grid_buckets > 0u && sslots && bkts && sout) {
                        id<MTLBuffer> meta_bind = bmeta ?: bkts;
                        size_t meta_off = bmeta ? c->b[9].off : 0;
                        if (use_moe_nax) {
                            // Gather x into contiguous sorted-bucket FP16 layout inside `sout` (0 extra RAM!).
                            [enc setComputePipelineState:st->moe_gather_x];
                            [enc setBuffer:xb offset:c->b[0].off atIndex:0];
                            [enc setBuffer:sslots offset:c->b[7].off atIndex:1];
                            [enc setBuffer:sout offset:c->b[5].off atIndex:2];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                            [enc dispatchThreads:MTLSizeMake(mp.hidden >> 2, mp.count * mp.top_k, 1)
                           threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)(mp.hidden >> 2)), 1, 1)];
                            if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                            [enc setComputePipelineState:st->moe_grouped_gate_up_nax];
                            [enc setBuffer:sout offset:c->b[5].off atIndex:0];
                            [enc setBuffer:sslots offset:c->b[7].off atIndex:1];
                            [enc setBuffer:bkts offset:c->b[8].off atIndex:2];
                            [enc setBuffer:pl offset:c->b[3].off atIndex:3];
                            [enc setBuffer:mid offset:c->b[4].off atIndex:4];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                            [enc setBuffer:meta_bind offset:meta_off atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 63u) / 64u, grid_buckets, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                            [enc setComputePipelineState:st->moe_grouped_down_nax];
                            [enc setBuffer:mid offset:c->b[4].off atIndex:0];
                            [enc setBuffer:sslots offset:c->b[7].off atIndex:1];
                            [enc setBuffer:wts offset:c->b[2].off atIndex:2];
                            [enc setBuffer:bkts offset:c->b[8].off atIndex:3];
                            [enc setBuffer:pl offset:c->b[3].off atIndex:4];
                            [enc setBuffer:sout offset:c->b[5].off atIndex:5];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                            [enc setBuffer:meta_bind offset:meta_off atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake((mp.hidden + 63u) / 64u, grid_buckets, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        } else {
                            [enc setComputePipelineState:st->moe_grouped_gate_up];
                            [enc setBuffer:xb offset:c->b[0].off atIndex:0];
                            [enc setBuffer:sslots offset:c->b[7].off atIndex:1];
                            [enc setBuffer:bkts offset:c->b[8].off atIndex:2];
                            [enc setBuffer:pl offset:c->b[3].off atIndex:3];
                            [enc setBuffer:mid offset:c->b[4].off atIndex:4];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                            [enc setBuffer:meta_bind offset:meta_off atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 3u) / 4u, grid_buckets, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                            [enc setComputePipelineState:st->moe_grouped_down];
                            [enc setBuffer:mid offset:c->b[4].off atIndex:0];
                            [enc setBuffer:sslots offset:c->b[7].off atIndex:1];
                            [enc setBuffer:wts offset:c->b[2].off atIndex:2];
                            [enc setBuffer:bkts offset:c->b[8].off atIndex:3];
                            [enc setBuffer:pl offset:c->b[3].off atIndex:4];
                            [enc setBuffer:sout offset:c->b[5].off atIndex:5];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                            [enc setBuffer:meta_bind offset:meta_off atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake((mp.hidden + 3u) / 4u, grid_buckets, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        }

                        uint32_t red_x = ((mp.hidden & 3u) == 0u) ? (mp.hidden >> 2) : mp.hidden;
                        [enc setComputePipelineState:st->moe_slot_reduce];
                        [enc setBuffer:sout offset:c->b[5].off atIndex:0];
                        [enc setBuffer:out offset:c->b[6].off atIndex:1];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(red_x, mp.count, 1)
                       threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)red_x), 1, 1)];
                    } else {
                        [enc setComputePipelineState:st->moe_gate_up_act];
                        [enc setBuffer:xb offset:c->b[0].off atIndex:0];
                        [enc setBuffer:ids offset:c->b[1].off atIndex:1];
                        [enc setBuffer:pl offset:c->b[3].off atIndex:2];
                        [enc setBuffer:mid offset:c->b[4].off atIndex:3];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 7u) / 8u, mp.count * mp.top_k, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                        if (mp.top_k >= 1u && mp.top_k <= 8u && st->moe_down_combine_par) {
                            [enc setComputePipelineState:st->moe_down_combine_par];
                            [enc setBuffer:mid offset:c->b[4].off atIndex:0];
                            [enc setBuffer:ids offset:c->b[1].off atIndex:1];
                            [enc setBuffer:wts offset:c->b[2].off atIndex:2];
                            [enc setBuffer:pl offset:c->b[3].off atIndex:3];
                            [enc setBuffer:out offset:c->b[6].off atIndex:4];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake((mp.hidden + 3u) / 4u, mp.count, 1)
                                threadsPerThreadgroup:MTLSizeMake(mp.top_k * 32u, 1, 1)];
                        } else {
                            [enc setComputePipelineState:st->moe_down_combine];
                            [enc setBuffer:mid offset:c->b[4].off atIndex:0];
                            [enc setBuffer:ids offset:c->b[1].off atIndex:1];
                            [enc setBuffer:wts offset:c->b[2].off atIndex:2];
                            [enc setBuffer:pl offset:c->b[3].off atIndex:3];
                            [enc setBuffer:out offset:c->b[6].off atIndex:4];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake((mp.hidden + 3u) / 4u, mp.count, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                    }
                    break;
                }
                case OpsOpLogitSoftcapGreedy: {
                    OpsLogitParams lp = c->p.logit;
                    uint32_t tiles = (lp.unpadded_vocab + 511u) / 512u;
                    [enc setComputePipelineState:st->logit_softcap_greedy];
                    [enc setBuffer:ops_buf(c->b[0]) offset:c->b[0].off atIndex:0];
                    [enc setBuffer:ops_buf(c->b[1]) offset:c->b[1].off atIndex:1];
                    [enc setBuffer:ops_buf(c->b[2]) offset:c->b[2].off atIndex:2];
                    [enc setBytes:&lp length:sizeof(lp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(tiles, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    break;
                }
                case OpsOpLmHeadGreedy: {
                    OpsLogitParams lp = c->p.logit;
                    uint32_t tiles = (lp.unpadded_vocab + 511u) / 512u;
                    id<MTLBuffer> xf = ops_buf(c->b[0]);
                    id<MTLBuffer> wids = ops_buf(c->b[1]);
                    id<MTLBuffer> wvals = ops_buf(c->b[2]);
                    id<MTLBuffer> wb = nil;
                    size_t w_off = 0, s_off = 0, b_off = 0;
                    bool can_fused = (st->affine4_greedy_head != nil && xf != nil && wids != nil && wvals != nil &&
                                      c->proj.layout.quant_fmt == 0u && c->proj.layout.bits == 4u &&
                                      c->proj.layout.group == 64u && c->proj.layout.format == 2u &&
                                      c->proj.layout.cols > 0u && c->proj.layout.cols <= 4096u &&
                                      (c->proj.layout.cols & 63u) == 0u && c->proj.rows >= lp.unpadded_vocab &&
                                      m5_bind_proj_direct(&c->proj, &wb, &w_off, &s_off, &b_off));
                    if (can_fused) {
                        OpsAff4GreedyParams gp = {lp.vocab, lp.unpadded_vocab, c->proj.layout.cols, lp.softcap};
                        [enc setComputePipelineState:st->affine4_greedy_head];
                        [enc setBuffer:xf offset:c->b[0].off atIndex:0];
                        [enc setBuffer:wb offset:w_off atIndex:1];
                        [enc setBuffer:wb offset:s_off atIndex:2];
                        [enc setBuffer:wb offset:b_off atIndex:3];
                        [enc setBuffer:wids offset:c->b[1].off atIndex:4];
                        [enc setBuffer:wvals offset:c->b[2].off atIndex:5];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(tiles, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        id<MTLBuffer> lg = ops_buf(c->b[3]);
                        if (!lg || !ops_encode_proj(linear, st, enc, &c->proj,
                                                    xf, c->b[0].off, nil, 0, nil, 0,
                                                    lg, c->b[3].off, 1u, false)) {
                            [enc endEncoding];
                            report(error, capacity, @"OpsLmHeadGreedy fallback projection failed");
                            return false;
                        }
                        if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        [enc setComputePipelineState:st->logit_softcap_greedy];
                        [enc setBuffer:lg offset:c->b[3].off atIndex:0];
                        [enc setBuffer:wids offset:c->b[1].off atIndex:1];
                        [enc setBuffer:wvals offset:c->b[2].off atIndex:2];
                        [enc setBytes:&lp length:sizeof(lp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(tiles, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    break;
                }
                case OpsOpMessageGateProjApply: {
                    struct { uint32_t count, rows, cols, pad; } dp = {
                        c->count, c->p.norm.dim, c->aux_u32, 0u
                    };
                    [enc setComputePipelineState:st->msg_gate_proj_apply];
                    [enc setBuffer:ops_buf(c->b[0]) offset:c->b[0].off atIndex:0];
                    [enc setBuffer:ops_buf(c->b[1]) offset:c->b[1].off atIndex:1];
                    [enc setBuffer:ops_buf(c->b[2]) offset:c->b[2].off atIndex:2];
                    [enc setBuffer:ops_buf(c->b[3]) offset:c->b[3].off atIndex:3];
                    [enc setBuffer:ops_buf(c->b[4]) offset:c->b[4].off atIndex:4];
                    [enc setBuffer:ops_buf(c->b[5]) offset:c->b[5].off atIndex:5];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((dp.rows + 7u) / 8u, dp.count, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    break;
                }
                default:
                    [enc endEncoding];
                    report(error, capacity, @"Unknown OpsCmd opcode");
                    return false;
            }
            if (step_prof) {
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                double dt = (cb.GPUEndTime > cb.GPUStartTime) ? (cb.GPUEndTime - cb.GPUStartTime) * 1000.0 : 0.0;
                uint32_t cat = (c->op < 19u) ? c->op : 19u;
                if (c->op == OpsOpProject && c->proj.layout.bits == 0u) cat = 20u;
                if (c->op == OpsOpMoeRun && c->p.moe.fmt == 1u) cat = 21u;
                prof_gpu_ms[cat] += dt;
                prof_cnt[cat] += 1u;
            }
        }

        if (step_prof) {
            static const char *kCatNames[22] = {
                "RmsNorm", "PrepHalfSum", "Project(Q)", "L2ClipScale",
                "ShortConv", "DynShortConv", "AttnResidual", "MsgPairNorm",
                "MsgGateApply", "SigmoidGate", "KvWrite", "AttnFlash",
                "MoeRoute", "MoeRun(NVFP4)", "CopyBuf", "LogitGreedy",
                "MsgGateProjApply", "ProjectMulti", "LmHeadGreedy", "Other",
                "Project(BF16)", "MoeRun(MXFP8)"
            };
            double tot = 0.0;
            for (int k = 0; k < 22; ++k) tot += prof_gpu_ms[k];
            uint32_t tok_n = (cmds[0].op == OpsOpRmsNorm) ? cmds[0].p.norm.count : 0u;
            fprintf(stderr, "=== [ops-prof2] tokens=%u cmds=%zu total_gpu=%.2fms ===\n", tok_n, cmd_count, tot);
            for (int k = 0; k < 22; ++k) {
                if (prof_cnt[k] > 0u) {
                    fprintf(stderr, "  %-18s n=%4u  total=%7.2fms  avg=%6.1fus  (%5.1f%%)\n",
                            kCatNames[k], prof_cnt[k], prof_gpu_ms[k],
                            prof_gpu_ms[k] * 1000.0 / prof_cnt[k],
                            tot > 0.0 ? 100.0 * prof_gpu_ms[k] / tot : 0.0);
                }
            }
            return true;
        }

        double t_cb0 = CFAbsoluteTimeGetCurrent();
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (use_mtl4) {
            if (@available(macOS 26.0, *)) {
                if (m4->overflow) {
                    [enc endEncoding];
                    [m4->cb[0] endCommandBuffer];
                    report(error, capacity, @"Metal 4 uniform buffer overflow in ops tape");
                    return false;
                }
                mtl4_commit_cb(m4, 0, nil);
                if (!mtl4_signal_and_wait(m4, &linear->waits, error, capacity)) return false;
            }
        } else
#endif
        {
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            linear->waits += 1;
            if (cb.status == MTLCommandBufferStatusError) {
                report(error, capacity, cb.error.localizedDescription ?: @"Metal ops command buffer error");
                return false;
            }
        }
        double cb_ms = (CFAbsoluteTimeGetCurrent() - t_cb0) * 1000.0;
        if (ops_prof == 1 && cmd_count >= 100) {
            fprintf(stderr, "[ops-prof] cmds=%zu barriers=%zu mtl4=%d wall=%.2fms\n",
                    cmd_count, hz.barriers, (int)use_mtl4, cb_ms);
        }
        return true;
    }
}
