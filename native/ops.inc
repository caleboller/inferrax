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
    uint32_t save_hist;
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
    uint32_t fuse_flags;
    float norm_eps;
    float conv_inv_scale;
    uint32_t pad0;
    uint32_t pad1;
} OpsMoeParams;

typedef struct {
    uint32_t count;
    uint32_t nq;
    uint32_t q_hd;
    uint32_t r_hd;
    uint32_t base_pos;
    float q_thresh;
    float r_thresh;
    float log_floor;
    float log_alpha;
} OpsQrClipParams;

typedef struct {
    uint32_t vocab;
    uint32_t unpadded_vocab;
    float softcap;
} OpsLogitParams;

typedef struct {
    uint32_t count;
    uint32_t dim;
    uint32_t n_taps;
    uint32_t tap_stride_rows;
    float eps;
    float alphas[4];
} OpsMixNormParams;

typedef struct {
    uint32_t count;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t base_pos;
    uint32_t has_norm;
    float eps;
    float rope_theta;
    uint32_t pad0;
} OpsQkRopeParams;

typedef struct {
    uint32_t count;
    uint32_t channels;
    uint32_t mode;
    uint32_t pad0;
} OpsConvHistParams;

typedef struct {
    uint32_t count;
    uint32_t cols;
    uint32_t vocab;
    uint32_t unpadded_vocab;
    uint32_t write_f16;
    float softcap;
    uint32_t n_tiles;
    uint32_t pad0;
} OpsBatchHeadParams;

typedef struct {
    uint32_t step;
    uint32_t rank;
    uint32_t hidden;
    uint32_t unpadded_vocab;
    uint32_t n_tiles;
    float softcap;
    uint32_t pad0;
    uint32_t pad1;
} OpsDsparkStepParams;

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
    OpsOpQrClipScale      = 19,
    OpsOpKvConvWrite      = 20,
    OpsOpMsgCtrlDownBatch = 21,
    OpsOpMsgGateBatch     = 22,
    OpsOpMixRmsNorm       = 23,
    OpsOpQkNormRope       = 24,
    OpsOpSwigluMul        = 25,
    OpsOpAddResid         = 26,
    OpsOpConvHist         = 27,
    OpsOpLmHeadBatch      = 28,
    OpsOpDsparkStep       = 29,
};

typedef struct {
    uint32_t count;
    uint32_t cols;
    uint32_t n_projs;
    uint32_t total_tg_x;
    float norm_eps;
    float conv_inv_scale;
    uint32_t has_conv;
    uint32_t has_resid;
    uint32_t has_copy;
    uint32_t pad0;
    uint32_t rows[8];
    uint32_t tg_end[8];
    uint32_t stream_idx[8];
    uint64_t x_addr[8];
    uint64_t gamma_addr[8];
    uint64_t norm_sq_addr[8];
    uint64_t w_addr[8];
    uint64_t s_addr[8];
    uint64_t b_addr[8];
    uint64_t y_addr[8];
    uint64_t conv_w_addr;
    uint64_t conv_state_addr;
    uint64_t resid_addr;
    uint64_t copy_dst_addr;
    uint64_t xh_addr;
    uint64_t xsum_addr;
} OpsMultiAff4Params;

typedef struct {
    uint32_t count;
    uint32_t cols;
    uint32_t n_streams;
    float norm_eps;
    uint64_t x_addr[8];
    uint64_t gamma_addr[8];
} OpsMultiPrepParams;

typedef struct {
    uint32_t n_ctrls;
    uint32_t hidden;
    uint32_t rank;
    float eps;
    uint32_t count;
    uint32_t pad0;
    uint64_t x_addr[3];
    uint64_t msg_addr[3];
    uint64_t down_w_addr[3];
    uint64_t hid_addr[3];
    uint64_t norm_sq_addr[3];
} OpsMsgCtrlDownParams;

typedef struct {
    uint32_t n_ctrls;
    uint32_t hidden;
    uint32_t rank;
    uint32_t count;
    uint64_t x_addr[3];
    uint64_t msg_addr[3];
    uint64_t hid_addr[3];
    uint64_t forget_w_addr[3];
    uint64_t gain_w_addr[3];
    uint64_t out_addr[3];
    uint64_t norm_sq_addr[3];
} OpsMsgGateBatchParams;

typedef struct {
    uint32_t count;
    uint32_t dim;
    uint32_t n_blocks;
    uint32_t has_partial;
    uint32_t n_queries;
    uint32_t normalize_values;
    uint32_t pre_normalized;
    float eps;
    uint32_t has_norm;
    float norm_eps;
    uint64_t gamma_addr[4];
    uint64_t out_addr[4];
} OpsAttnResFastParams;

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
        OpsQrClipParams qr_clip;
        OpsConvParams conv;
        OpsAttnResParams attn_res;
        OpsAttnParams attn;
        OpsRouteParams route;
        OpsMoeParams moe;
        OpsLogitParams logit;
        OpsMixNormParams mix_norm;
        OpsQkRopeParams qk_rope;
        OpsConvHistParams conv_hist;
        OpsBatchHeadParams batch_head;
        OpsDsparkStepParams dspark;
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
    id<MTLComputePipelineState> affine4_multi_batch;
    id<MTLComputePipelineState> multi_prep_xh;
    id<MTLComputePipelineState> affine4_multi_batch_n[7];
    id<MTLComputePipelineState> affine4_greedy_head;
    id<MTLComputePipelineState> rms_norm;
    id<MTLComputePipelineState> l2_clip_scale;
    id<MTLComputePipelineState> qr_clip_scale;
    id<MTLComputePipelineState> short_conv;
    id<MTLComputePipelineState> short_conv_par;
    id<MTLComputePipelineState> short_conv_state;
    id<MTLComputePipelineState> dyn_short_conv;
    id<MTLComputePipelineState> dyn_short_conv_par;
    id<MTLComputePipelineState> attn_residual;
    id<MTLComputePipelineState> attn_residual_fast;
    id<MTLComputePipelineState> msg_pair_norm;
    id<MTLComputePipelineState> msg_gate_apply;
    id<MTLComputePipelineState> msg_gate_proj_apply;
    id<MTLComputePipelineState> msg_ctrl_down_batch;
    id<MTLComputePipelineState> msg_gate_proj_apply_batch;
    id<MTLComputePipelineState> sigmoid_gate_mul;
    id<MTLComputePipelineState> kv_write;
    id<MTLComputePipelineState> kv_conv_write;
    id<MTLComputePipelineState> attn_flash;
    id<MTLComputePipelineState> attn_flash_1pass;
    id<MTLComputePipelineState> attn_flash_tiled;
    id<MTLComputePipelineState> attn_flash_nax;
    id<MTLComputePipelineState> attn_split_decode;
    id<MTLComputePipelineState> attn_split_reduce;
    id<MTLComputePipelineState> moe_route;
    id<MTLComputePipelineState> moe_route_128;
    id<MTLComputePipelineState> moe_gate_up_act;
    id<MTLComputePipelineState> moe_down_combine;
    id<MTLComputePipelineState> moe_down_combine_par;
    id<MTLComputePipelineState> moe_build_buckets;
    id<MTLComputePipelineState> moe_prep_x_half;
    id<MTLComputePipelineState> moe_gather_x;
    id<MTLComputePipelineState> moe_grouped_gate_up;
    id<MTLComputePipelineState> moe_grouped_down;
    id<MTLComputePipelineState> moe_grouped_gate_up_t4;
    id<MTLComputePipelineState> moe_grouped_down_t4;
    id<MTLComputePipelineState> moe_grouped_gate_up_nax;
    id<MTLComputePipelineState> moe_grouped_down_nax;
    id<MTLComputePipelineState> moe_grouped_gate_up_mxfp8_nax;
    id<MTLComputePipelineState> moe_grouped_down_mxfp8_nax;
    id<MTLComputePipelineState> moe_slot_reduce;
    id<MTLComputePipelineState> moe_slot_reduce_conv;
    id<MTLComputePipelineState> logit_softcap_greedy;
    id<MTLComputePipelineState> mix_rms_norm;
    id<MTLComputePipelineState> qk_norm_rope;
    id<MTLComputePipelineState> swiglu_mul;
    id<MTLComputePipelineState> add_resid;
    id<MTLComputePipelineState> conv_hist;
    id<MTLComputePipelineState> affine4_batch_head;
    id<MTLComputePipelineState> affine4_batch_head_nax;
    id<MTLComputePipelineState> f32_to_f16;
    id<MTLComputePipelineState> dspark_rnn_step;
    id<MTLComputePipelineState> dspark_fold_argmax;
    id<MTLComputePipelineState> argmax_reduce_to_tok;
    id<MTLComputePipelineState> ops_f32_to_half_sum;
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
    // Load non-NAX SIMT kernels from `linear->library` (exact IEEE association so count==1
    // and count=2..=8 speculative verify stay 100% bit-exact), and Metal 4.1 NAX kernels
    // from `linear->nax_library`.
    id<MTLLibrary> lib = linear->library;
    id<MTLLibrary> fast = linear->nax_library ?: linear->library;
    EmlxOpsState *st = [EmlxOpsState new];
    if (!st || !lib) {
        report(error, capacity, @"Could not initialize Metal ops state");
        return nil;
    }
    NSError *err = nil;
    NSString *names[] = {
        @"ops_copy_f32", @"ops_copy_u8",
        @"ops_dense_bf16_smallk", @"ops_dense_bf16_decode_k4", @"ops_dense_bf16_gemm_tiled",
        @"ops_affine4_multi_decode", @"ops_affine4_multi_batch", @"ops_multi_prep_xh",
        @"ops_affine4_multi_batch_n2", @"ops_affine4_multi_batch_n3", @"ops_affine4_multi_batch_n4",
        @"ops_affine4_multi_batch_n5", @"ops_affine4_multi_batch_n6", @"ops_affine4_multi_batch_n7",
        @"ops_affine4_multi_batch_n8", @"ops_affine4_greedy_head",
        @"ops_rms_norm", @"ops_l2_clip_scale", @"ops_qr_clip_scale",
        @"ops_short_conv", @"ops_short_conv_par", @"ops_short_conv_state",
        @"ops_dyn_short_conv", @"ops_dyn_short_conv_par",
        @"ops_attn_residual", @"ops_attn_residual_fast",
        @"ops_message_pair_norm", @"ops_message_gate_apply", @"ops_message_gate_proj_apply",
        @"ops_msg_ctrl_down_batch", @"ops_msg_gate_proj_apply_batch",
        @"ops_sigmoid_gate_mul", @"ops_kv_write", @"ops_kv_conv_write", @"ops_attn_flash", @"ops_attn_flash_1pass", @"ops_attn_flash_tiled",
        @"ops_attn_split_decode", @"ops_attn_split_reduce",
        @"ops_moe_route", @"ops_moe_route_128", @"ops_moe_gate_up_act", @"ops_moe_down_combine", @"ops_moe_down_combine_par",
        @"ops_moe_build_buckets", @"ops_moe_prep_x_half", @"ops_moe_grouped_gate_up", @"ops_moe_grouped_down",
        @"ops_moe_grouped_gate_up_t4", @"ops_moe_grouped_down_t4", @"ops_moe_slot_reduce", @"ops_moe_slot_reduce_conv",
        @"ops_logit_softcap_greedy",
        @"ops_mix_rms_norm", @"ops_qk_norm_rope", @"ops_swiglu_mul", @"ops_add_resid",
        @"ops_conv_hist", @"ops_affine4_batch_head", @"ops_f32_to_f16",
        @"ops_dspark_rnn_step", @"ops_dspark_fold_argmax", @"ops_argmax_reduce_to_tok",
        @"ops_f32_to_half_sum",
        @"prefill_f32_to_half_sum", @"prefill_dense_gemm"
    };
    id<MTLComputePipelineState> __strong *dsts[] = {
        &st->copy_f32, &st->copy_u8,
        &st->dense_bf16_smallk, &st->dense_bf16_decode_k4, &st->dense_bf16_gemm_tiled,
        &st->affine4_multi_decode, &st->affine4_multi_batch, &st->multi_prep_xh,
        &st->affine4_multi_batch_n[0], &st->affine4_multi_batch_n[1], &st->affine4_multi_batch_n[2],
        &st->affine4_multi_batch_n[3], &st->affine4_multi_batch_n[4], &st->affine4_multi_batch_n[5],
        &st->affine4_multi_batch_n[6], &st->affine4_greedy_head,
        &st->rms_norm, &st->l2_clip_scale, &st->qr_clip_scale,
        &st->short_conv, &st->short_conv_par, &st->short_conv_state,
        &st->dyn_short_conv, &st->dyn_short_conv_par,
        &st->attn_residual, &st->attn_residual_fast,
        &st->msg_pair_norm, &st->msg_gate_apply, &st->msg_gate_proj_apply,
        &st->msg_ctrl_down_batch, &st->msg_gate_proj_apply_batch,
        &st->sigmoid_gate_mul, &st->kv_write, &st->kv_conv_write, &st->attn_flash, &st->attn_flash_1pass, &st->attn_flash_tiled,
        &st->attn_split_decode, &st->attn_split_reduce,
        &st->moe_route, &st->moe_route_128, &st->moe_gate_up_act, &st->moe_down_combine, &st->moe_down_combine_par,
        &st->moe_build_buckets, &st->moe_prep_x_half, &st->moe_grouped_gate_up, &st->moe_grouped_down,
        &st->moe_grouped_gate_up_t4, &st->moe_grouped_down_t4, &st->moe_slot_reduce, &st->moe_slot_reduce_conv,
        &st->logit_softcap_greedy,
        &st->mix_rms_norm, &st->qk_norm_rope, &st->swiglu_mul, &st->add_resid,
        &st->conv_hist, &st->affine4_batch_head, &st->f32_to_f16,
        &st->dspark_rnn_step, &st->dspark_fold_argmax, &st->argmax_reduce_to_tok,
        &st->ops_f32_to_half_sum,
        &st->f32_to_half_sum, &st->prefill_dense_gemm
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
        id<MTLFunction> fnMgu8 = [fast newFunctionWithName:@"ops_moe_grouped_gate_up_mxfp8_nax"];
        if (fnMgu8) st->moe_grouped_gate_up_mxfp8_nax = [dev newComputePipelineStateWithFunction:fnMgu8 error:nil];
        id<MTLFunction> fnMdn8 = [fast newFunctionWithName:@"ops_moe_grouped_down_mxfp8_nax"];
        if (fnMdn8) st->moe_grouped_down_mxfp8_nax = [dev newComputePipelineStateWithFunction:fnMdn8 error:nil];
        id<MTLFunction> fnAfn = [fast newFunctionWithName:@"ops_attn_flash_nax"];
        if (fnAfn) st->attn_flash_nax = [dev newComputePipelineStateWithFunction:fnAfn error:nil];
        id<MTLFunction> fnBhn = [fast newFunctionWithName:@"ops_affine4_batch_head_nax"];
        if (fnBhn) st->affine4_batch_head_nax = [dev newComputePipelineStateWithFunction:fnBhn error:nil];
    }
    linear->ops = st;
    return st;
}

static inline id<MTLBuffer> ops_buf(OpsBuf b) {
    return b.buf ? (__bridge id<MTLBuffer>)b.buf : nil;
}

// Bind raw dense BF16 weights whether stored via native dense packing (`quant_fmt == 0, format == 2`)
// or direct QuantFormat::Bf16 upload (`quant_fmt == 2`).
static inline bool ops_bind_bf16_raw(const Projection *pj, id<MTLBuffer> __strong *wb, size_t *w_off) {
    if (!pj || !pj->packed || pj->layout.bits != 0u) return false;
    if (pj->layout.quant_fmt == 2u) {
        *wb = (__bridge id<MTLBuffer>)pj->packed;
        *w_off = pj->packed_offset;
        return (*wb != nil);
    }
    if (pj->layout.quant_fmt == 0u && pj->layout.format == 2u) {
        id<MTLBuffer> tmp = nil;
        size_t s_off = 0, b_off = 0;
        if (!m5_bind_proj_direct(pj, &tmp, w_off, &s_off, &b_off)) return false;
        *wb = tmp;
        return (*wb != nil);
    }
    return false;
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
            if (count <= 8u && s.cols <= 128u && st->dense_bf16_smallk) {
                [enc setComputePipelineState:st->dense_bf16_smallk];
                [enc setBuffer:x_f32 offset:x_f32_off atIndex:0];
                [enc setBuffer:wb offset:w_off atIndex:1];
                [enc setBuffer:y_buf offset:y_off atIndex:2];
                [enc setBytes:&dp length:sizeof(dp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((job->rows + 7u) / 8u, count, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return true;
            }
            if (count <= 8u && job->rows <= 512u && s.cols >= 512u && (s.cols & 15u) == 0u && st->dense_bf16_decode_k4) {
                [enc setComputePipelineState:st->dense_bf16_decode_k4];
                [enc setBuffer:x_f32 offset:x_f32_off atIndex:0];
                [enc setBuffer:wb offset:w_off atIndex:1];
                [enc setBuffer:y_buf offset:y_off atIndex:2];
                [enc setBytes:&dp length:sizeof(dp) atIndex:3];
                [enc setBuffer:x_f32 offset:0 atIndex:4];
                [enc setBuffer:x_f32 offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(job->rows, 1, 1)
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
    if (!use_nax && count <= 8u && u4_g64 && s.cols <= 4096u && job->rows > 0u &&
        st->affine4_multi_decode != nil && wb.gpuAddress != 0 && y_buf.gpuAddress != 0 && x_f32.gpuAddress != 0) {
        bool use_xh = (count >= 2u && x_h != nil && x_sum != nil &&
                       x_h.gpuAddress != 0 && x_sum.gpuAddress != 0 &&
                       x_h_off + count * s.cols * 2u <= x_h.length &&
                       x_sum_off + count * (s.cols >> 6) * 4u <= x_sum.length &&
                       st->multi_prep_xh != nil && st->affine4_multi_batch_n[count - 2u] != nil);
        bool use_batch = (!use_xh && count >= 2u && st->affine4_multi_batch != nil);
        OpsMultiAff4Params mp = {0};
        mp.count = (uint32_t)count;
        mp.cols = s.cols;
        mp.n_projs = 1u;
        mp.rows[0] = (uint32_t)job->rows;
        mp.tg_end[0] = use_xh
            ? ((count <= 5u) ? (((uint32_t)job->rows + 7u) / 8u) : (((uint32_t)job->rows + 3u) / 4u))
            : (use_batch ? (((uint32_t)job->rows + 7u) / 8u) : (((uint32_t)job->rows + 15u) / 16u));
        mp.total_tg_x = mp.tg_end[0];
        mp.stream_idx[0] = 0u;
        mp.x_addr[0] = x_f32.gpuAddress + x_f32_off;
        mp.w_addr[0] = wb.gpuAddress + w_off;
        mp.s_addr[0] = wb.gpuAddress + s_off;
        mp.b_addr[0] = wb.gpuAddress + b_off;
        mp.y_addr[0] = y_buf.gpuAddress + y_off;
        if (use_xh) {
            OpsMultiPrepParams pp = {0};
            pp.count = (uint32_t)count;
            pp.cols = s.cols;
            pp.n_streams = 1u;
            pp.x_addr[0] = mp.x_addr[0];
            [enc useResource:x_f32 usage:MTLResourceUsageRead];
            [enc setComputePipelineState:st->multi_prep_xh];
            [enc setBuffer:x_h offset:x_h_off atIndex:0];
            [enc setBuffer:x_sum offset:x_sum_off atIndex:1];
            [enc setBytes:&pp length:sizeof(pp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(count, 1u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (enc.dispatchType == MTLDispatchTypeConcurrent) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            mp.xh_addr = x_h.gpuAddress + x_h_off;
            mp.xsum_addr = x_sum.gpuAddress + x_sum_off;
            [enc useResource:x_h usage:MTLResourceUsageRead];
            [enc useResource:x_sum usage:MTLResourceUsageRead];
            [enc useResource:wb usage:MTLResourceUsageRead];
            [enc useResource:y_buf usage:MTLResourceUsageWrite];
            [enc setComputePipelineState:st->affine4_multi_batch_n[count - 2u]];
            [enc setBytes:&mp length:sizeof(mp) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(mp.total_tg_x, 1u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return true;
        }
        [enc useResource:x_f32 usage:MTLResourceUsageRead];
        [enc useResource:wb usage:MTLResourceUsageRead];
        [enc useResource:y_buf usage:MTLResourceUsageWrite];
        [enc setComputePipelineState:use_batch ? st->affine4_multi_batch : st->affine4_multi_decode];
        [enc setBytes:&mp length:sizeof(mp) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(mp.total_tg_x, use_batch ? 1u : count, 1)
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
                              const OpsBuf *extra_bufs, size_t extra_buf_count,
                              bool use_concurrent) {
    if (!use_concurrent) return;
    void *ins[48];
    void *outs[24];
    size_t ni = 0, no = 0;
    bool force = false;
    #define HZ_IN(idx)  do { if (c->b[idx].buf && ni < 48u) ins[ni++] = c->b[idx].buf; } while (0)
    #define HZ_OUT(idx) do { if (c->b[idx].buf && no < 24u) outs[no++] = c->b[idx].buf; } while (0)
    #define HZ_IN_PTR(ptr)  do { if ((ptr) && ni < 48u) ins[ni++] = (ptr); } while (0)
    #define HZ_OUT_PTR(ptr) do { if ((ptr) && no < 24u) outs[no++] = (ptr); } while (0)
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
            if ((c->flags & 1u) != 0u && c->count >= 16u) { HZ_IN(1); HZ_IN(2); }
            else if (c->count >= 2u && c->count <= 8u && c->b[1].buf && c->b[2].buf) { HZ_OUT(1); HZ_OUT(2); }
            if ((c->flags & 2u) != 0u) { HZ_IN(4); HZ_IN(5); }
            HZ_OUT(3);
            if (c->proj.layout.quant_fmt != 0u && c->count >= 8u) force = true;
            break;
        case OpsOpProjectMulti: {
            uint32_t np = c->aux_u32 & 0xFFu;
            uint32_t start_idx = c->aux_u32 >> 8;
            if (np > 8u) np = 8u;
            if ((c->flags & 2u) != 0u) {
                uint32_t bstart = (uint32_t)c->bytes;
                for (uint32_t k = 0u; k < np; ++k) {
                    size_t bi = (size_t)bstart + k * 4u;
                    if (extra_bufs && bi + 3u < extra_buf_count) {
                        HZ_IN_PTR(extra_bufs[bi + 0u].buf);
                        HZ_IN_PTR(extra_bufs[bi + 1u].buf);
                        HZ_IN_PTR(extra_bufs[bi + 2u].buf);
                        HZ_OUT_PTR(extra_bufs[bi + 3u].buf);
                    }
                    if (c->count >= 8u && extra_projs && (size_t)start_idx + k < extra_count &&
                        extra_projs[start_idx + k].layout.quant_fmt != 0u) {
                        force = true;
                    }
                }
                if (c->count >= 2u && c->count <= 8u && c->b[1].buf && c->b[2].buf) { HZ_OUT(1); HZ_OUT(2); }
                if ((c->flags & 4u) != 0u) { HZ_IN(3); HZ_IN(4); HZ_OUT(4); }
                if ((c->flags & 24u) != 0u) { HZ_IN(5); }
                if ((c->flags & 16u) != 0u) { HZ_OUT(6); }
            } else {
                HZ_IN(0);
                if ((c->flags & 1u) != 0u && c->count >= 16u) { HZ_IN(1); HZ_IN(2); }
                else if (c->count >= 2u && c->count <= 8u && c->b[1].buf && c->b[2].buf) { HZ_OUT(1); HZ_OUT(2); }
                for (uint32_t k = 0u; k < np && k < 6u; ++k) {
                    HZ_OUT(3u + k);
                    if (c->count >= 8u && extra_projs && (size_t)start_idx + k < extra_count &&
                        extra_projs[start_idx + k].layout.quant_fmt != 0u) {
                        force = true;
                    }
                }
            }
            break;
        }
        case OpsOpL2ClipScale:
            HZ_IN(0); HZ_OUT(0);
            if (c->p.l2clip.has_scale) HZ_IN(1);
            break;
        case OpsOpQrClipScale:
            HZ_IN(0); HZ_OUT(0); HZ_IN(1);
            HZ_IN(2); HZ_OUT(2); HZ_IN(3);
            break;
        case OpsOpShortConv:
            HZ_IN(0); HZ_IN(1); HZ_IN(2); HZ_OUT(2);
            if (c->p.conv.has_resid) HZ_IN(3);
            HZ_OUT(4);
            if (c->p.conv.save_hist) HZ_OUT(5);
            break;
        case OpsOpDynShortConv:
            HZ_IN(0); HZ_IN(1); HZ_IN(2); HZ_IN(3); HZ_OUT(3); HZ_OUT(4);
            if (c->p.conv.save_hist) HZ_OUT(5);
            break;
        case OpsOpAttnResidual:
            HZ_IN(0);
            if (c->p.attn_res.has_partial) HZ_IN(1);
            HZ_IN(2);
            HZ_OUT(3);
            if ((c->flags & 2u) != 0u) { HZ_OUT(4); HZ_OUT(5); HZ_OUT(6); }
            if ((c->flags & 1u) != 0u) { HZ_IN(7); HZ_IN(8); HZ_IN(9); HZ_IN(10); }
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
        case OpsOpMsgCtrlDownBatch: {
            uint32_t nc = c->aux_u32 & 0xFFu;
            if (nc > 3u) nc = 3u;
            for (uint32_t k = 0u; k < nc; ++k) {
                HZ_IN(k); HZ_IN(3u + k); HZ_OUT(6u + k); HZ_OUT(9u + k);
            }
            break;
        }
        case OpsOpMsgGateBatch: {
            uint32_t nc = c->aux_u32 & 0xFFu;
            if (nc > 3u) nc = 3u;
            uint32_t bstart = (uint32_t)c->bytes;
            for (uint32_t k = 0u; k < nc; ++k) {
                HZ_IN(k); HZ_IN(3u + k); HZ_IN(6u + k); HZ_OUT(9u + k);
                if (extra_bufs && (size_t)bstart + k < extra_buf_count) {
                    HZ_IN_PTR(extra_bufs[bstart + k].buf);
                    HZ_OUT_PTR(extra_bufs[bstart + k].buf);
                }
            }
            break;
        }
        case OpsOpSigmoidGateMul:
            HZ_IN(0); HZ_OUT(0); HZ_IN(1);
            break;
        case OpsOpKvWrite:
            HZ_IN(0); HZ_IN(1); HZ_OUT(2); HZ_OUT(3);
            if (c->p.attn.kv_int8) { HZ_OUT(4); HZ_OUT(5); }
            break;
        case OpsOpKvConvWrite:
            HZ_IN(0); HZ_IN(1); HZ_OUT(2); HZ_OUT(3);
            if (c->p.attn.kv_int8) { HZ_OUT(4); HZ_OUT(5); }
            HZ_IN(6); HZ_IN(7); HZ_IN(8); HZ_OUT(8); HZ_IN(9); HZ_OUT(9);
            if (c->p.attn.splits != 0u) { HZ_IN(10); HZ_IN(11); }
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
            HZ_IN(0); HZ_IN(3);
            HZ_OUT(4); HZ_OUT(6);
            if (c->aux_u32 == 0u) {
                // Decode fused mode: b[5]=gamma, b[7]=norm_sq, b[8]=conv_w, b[9]=conv_state, b[10]=resid
                if ((c->p.moe.fuse_flags & 8u) != 0u) {
                    uint32_t bstart = (uint32_t)c->bytes;
                    if (extra_bufs && (size_t)bstart + 1u < extra_buf_count) {
                        HZ_IN_PTR(extra_bufs[bstart + 0u].buf);
                        if ((c->p.moe.fuse_flags & 16u) != 0u) HZ_IN_PTR(extra_bufs[bstart + 1u].buf);
                    }
                    HZ_OUT(1); HZ_OUT(2);
                } else {
                    HZ_IN(1); HZ_IN(2);
                }
                if ((c->p.moe.fuse_flags & 1u) != 0u) { HZ_IN(5); HZ_IN(7); }
                if ((c->p.moe.fuse_flags & 2u) != 0u) { HZ_IN(8); HZ_IN(9); HZ_OUT(9); }
                if ((c->p.moe.fuse_flags & 4u) != 0u) { HZ_IN(10); }
            } else {
                HZ_IN(1); HZ_IN(2);
                HZ_IN(7); HZ_IN(8); HZ_IN(9);
                HZ_OUT(5);
                if (c->b[9].buf && c->p.moe.fixed_buckets == 0u) {
                    HZ_OUT(7); HZ_OUT(8); HZ_OUT(9);
                }
                if (c->b[10].buf) HZ_OUT(10);
                if (c->b[11].buf) HZ_IN(11);
                if ((c->p.moe.fuse_flags & 2u) != 0u) {
                    uint32_t bstart = (uint32_t)c->bytes;
                    if (extra_bufs && (size_t)bstart + 3u < extra_buf_count) {
                        HZ_IN_PTR(extra_bufs[bstart + 0u].buf);
                        HZ_IN_PTR(extra_bufs[bstart + 1u].buf);
                        HZ_OUT_PTR(extra_bufs[bstart + 1u].buf);
                        if ((c->p.moe.fuse_flags & 4u) != 0u) HZ_IN_PTR(extra_bufs[bstart + 2u].buf);
                        if ((c->p.moe.fuse_flags & 256u) != 0u) HZ_OUT_PTR(extra_bufs[bstart + 3u].buf);
                    }
                }
            }
            break;
        case OpsOpLogitSoftcapGreedy:
            HZ_IN(0); HZ_OUT(0); HZ_OUT(1); HZ_OUT(2);
            break;
        case OpsOpLmHeadGreedy:
            HZ_IN(0); HZ_OUT(1); HZ_OUT(2); HZ_OUT(3);
            break;
        case OpsOpMixRmsNorm:
            HZ_IN(0); HZ_IN(1); HZ_OUT(2);
            break;
        case OpsOpQkNormRope:
            HZ_IN(0); HZ_OUT(0);
            if (c->p.qk_rope.has_norm) HZ_IN(1);
            break;
        case OpsOpSwigluMul:
            HZ_IN(0); HZ_IN(1); HZ_OUT(2);
            break;
        case OpsOpAddResid:
            HZ_IN(0); HZ_OUT(0); HZ_IN(1);
            break;
        case OpsOpConvHist:
            if (c->p.conv_hist.mode == 0u) {
                HZ_IN(0); HZ_IN(1); HZ_OUT(2);
            } else {
                HZ_IN(2); HZ_OUT(0);
            }
            break;
        case OpsOpLmHeadBatch:
            HZ_IN(0); HZ_IN(1); HZ_IN(2);
            HZ_OUT(3); HZ_OUT(4); HZ_OUT(5); HZ_OUT(6);
            break;
        case OpsOpDsparkStep:
            // Sequential RNN + fold_argmax + reduce_to_tok: touches state_in/out, tok_seq, latent, wins
            for (uint32_t k = 0u; k < 12u; ++k) { HZ_IN(k); }
            HZ_OUT(1); HZ_OUT(7); HZ_OUT(8);
            if (extra_bufs && (size_t)c->bytes + 5u < extra_buf_count) {
                HZ_IN_PTR(extra_bufs[(size_t)c->bytes + 0u].buf);
                HZ_IN_PTR(extra_bufs[(size_t)c->bytes + 1u].buf);
                HZ_IN_PTR(extra_bufs[(size_t)c->bytes + 2u].buf);
                HZ_IN_PTR(extra_bufs[(size_t)c->bytes + 3u].buf);
                HZ_OUT_PTR(extra_bufs[(size_t)c->bytes + 4u].buf);
                HZ_OUT_PTR(extra_bufs[(size_t)c->bytes + 5u].buf);
            }
            break;
        default:
            force = true;
            break;
    }
    #undef HZ_IN
    #undef HZ_OUT
    #undef HZ_IN_PTR
    #undef HZ_OUT_PTR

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
                      const OpsBuf *extra_bufs, size_t extra_buf_count,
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
        static int prof_ver_seen = 0;
        static int prof_pf_seen = 0;
        if (ops_prof == 2 && cmd_count >= 100) {
            uint32_t tok_n = (cmds[0].op == OpsOpRmsNorm) ? cmds[0].p.norm.count : 0u;
            if (tok_n == 1u && cmd_count >= 400) {
                if (++prof_dec_seen == 5) step_prof = true;
            } else if ((tok_n == 5u || tok_n == 8u) && cmd_count >= 400) {
                if (++prof_ver_seen == 3) step_prof = true;
            } else if (tok_n >= 512u) {
                if (++prof_pf_seen == 1) step_prof = true;
            }
        }
        double prof_gpu_ms[34] = {0};
        uint32_t prof_cnt[34] = {0};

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
                ops_hz_before_cmd(&hz, enc, c, extra_projs, extra_count, extra_bufs, extra_buf_count, is_conc);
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
                    struct { uint32_t m, cols, write_back, pad; float silu_scale; } hp = {m, cols, 0u, 0u, 0.0f};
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
                    bool use_nax = ((c->flags & 1u) != 0u) && (c->count >= 16u);
                    if ((c->flags & 2u) != 0u && c->count <= 8u && c->proj.layout.bits == 0u &&
                        c->proj.rows <= 512u && c->proj.layout.cols >= 512u &&
                        (c->proj.layout.cols & 15u) == 0u && st->dense_bf16_decode_k4) {
                        id<MTLBuffer> wb = nil;
                        size_t w_off = 0;
                        id<MTLBuffer> gb = ops_buf(c->b[4]);
                        if (gb && ops_bind_bf16_raw(&c->proj, &wb, &w_off)) {
                            uint32_t eps_bits = 0u;
                            float eps_val = c->p.norm.eps;
                            memcpy(&eps_bits, &eps_val, sizeof(eps_bits));
                            struct { uint32_t count, rows, cols, pad; } dp = {
                                c->count, (uint32_t)c->proj.rows, c->proj.layout.cols, eps_bits
                            };
                            [enc setComputePipelineState:st->dense_bf16_decode_k4];
                            [enc setBuffer:xf offset:c->b[0].off atIndex:0];
                            [enc setBuffer:wb offset:w_off atIndex:1];
                            [enc setBuffer:y offset:c->b[3].off atIndex:2];
                            [enc setBytes:&dp length:sizeof(dp) atIndex:3];
                            [enc setBuffer:gb offset:c->b[4].off atIndex:4];
                            [enc setBuffer:xf offset:0 atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(c->proj.rows, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            break;
                        }
                    }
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
                    bool has_eb = (c->flags & 2u) != 0u;
                    uint32_t bstart = (uint32_t)c->bytes;
                    if (np == 0u || np > 8u || !extra_projs || (size_t)start_idx + np > extra_count ||
                        (has_eb && (!extra_bufs || (size_t)bstart + np * 4u > extra_buf_count))) {
                        [enc endEncoding];
                        report(error, capacity, @"OpsProjectMulti invalid projection slice");
                        return false;
                    }
                    id<MTLBuffer> xf_def = ops_buf(c->b[0]);
                    id<MTLBuffer> xh = ops_buf(c->b[1]);
                    id<MTLBuffer> xs = ops_buf(c->b[2]);
                    bool use_nax = ((c->flags & 1u) != 0u) && (c->count >= 16u);

                    bool can_fuse = (!use_nax && c->count <= 8u && st->affine4_multi_decode != nil);
                    bool use_xh = false;
                    bool use_multi_batch = false;
                    OpsMultiAff4Params mp = {0};
                    OpsMultiPrepParams pp = {0};
                    id<MTLBuffer> xbufs[8] = {nil};
                    id<MTLBuffer> gbufs[8] = {nil};
                    id<MTLBuffer> nbufs[8] = {nil};
                    id<MTLBuffer> wbufs[8] = {nil};
                    id<MTLBuffer> ybufs[8] = {nil};
                    if (can_fuse) {
                        uint32_t cols0 = extra_projs[start_idx].layout.cols;
                        if (cols0 == 0u || cols0 > 4096u || (cols0 & 63u) != 0u) can_fuse = false;
                        mp.count = c->count;
                        mp.cols = cols0;
                        mp.n_projs = np;
                        mp.norm_eps = c->p.norm.eps;
                        mp.conv_inv_scale = c->p.norm.norm_offset;
                        pp.count = c->count;
                        pp.cols = cols0;
                        pp.norm_eps = c->p.norm.eps;
                        uint32_t n_streams = 0u;
                        for (uint32_t k = 0u; k < np && can_fuse; ++k) {
                            const Projection *pj = &extra_projs[start_idx + k];
                            id<MTLBuffer> wb = nil;
                            size_t w_off = 0, s_off = 0, b_off = 0;
                            OpsBuf xb_s = has_eb ? extra_bufs[bstart + k * 4u + 0u] : c->b[0];
                            OpsBuf gb_s = has_eb ? extra_bufs[bstart + k * 4u + 1u] : (OpsBuf){NULL, 0};
                            OpsBuf nb_s = has_eb ? extra_bufs[bstart + k * 4u + 2u] : (OpsBuf){NULL, 0};
                            OpsBuf yb_s = has_eb ? extra_bufs[bstart + k * 4u + 3u] : c->b[3u + k];
                            id<MTLBuffer> xb = ops_buf(xb_s);
                            id<MTLBuffer> gb = ops_buf(gb_s);
                            id<MTLBuffer> nb = ops_buf(nb_s);
                            id<MTLBuffer> yb = ops_buf(yb_s);
                            if (!xb || !yb || pj->layout.quant_fmt != 0u || pj->layout.bits != 4u ||
                                pj->layout.group != 64u || pj->layout.format != 2u ||
                                pj->layout.cols != cols0 || pj->rows == 0u ||
                                !m5_bind_proj_direct(pj, &wb, &w_off, &s_off, &b_off) ||
                                xb.gpuAddress == 0 || wb.gpuAddress == 0 || yb.gpuAddress == 0) {
                                can_fuse = false;
                                break;
                            }
                            xbufs[k] = xb; gbufs[k] = gb; nbufs[k] = nb; wbufs[k] = wb; ybufs[k] = yb;
                            mp.rows[k] = (uint32_t)pj->rows;
                            mp.x_addr[k] = xb.gpuAddress + xb_s.off;
                            mp.gamma_addr[k] = gb ? (gb.gpuAddress + gb_s.off) : 0ull;
                            mp.norm_sq_addr[k] = nb ? (nb.gpuAddress + nb_s.off) : 0ull;
                            mp.w_addr[k] = wb.gpuAddress + w_off;
                            mp.s_addr[k] = wb.gpuAddress + s_off;
                            mp.b_addr[k] = wb.gpuAddress + b_off;
                            mp.y_addr[k] = yb.gpuAddress + yb_s.off;
                            uint32_t found_s = n_streams;
                            for (uint32_t s = 0u; s < n_streams; ++s) {
                                if (pp.x_addr[s] == mp.x_addr[k] && pp.gamma_addr[s] == mp.gamma_addr[k]) {
                                    found_s = s;
                                    break;
                                }
                            }
                            if (found_s == n_streams) {
                                pp.x_addr[n_streams] = mp.x_addr[k];
                                pp.gamma_addr[n_streams] = mp.gamma_addr[k];
                                ++n_streams;
                            }
                            mp.stream_idx[k] = found_s;
                        }
                        pp.n_streams = n_streams;
                        use_xh = (can_fuse && c->count >= 2u && xh != nil && xs != nil &&
                                  xh.gpuAddress != 0 && xs.gpuAddress != 0 &&
                                  c->b[1].off + (size_t)n_streams * c->count * cols0 * 2u <= xh.length &&
                                  c->b[2].off + (size_t)n_streams * c->count * (cols0 >> 6) * 4u <= xs.length &&
                                  st->multi_prep_xh != nil && st->affine4_multi_batch_n[c->count - 2u] != nil);
                        use_multi_batch = (can_fuse && !use_xh && c->count >= 2u && st->affine4_multi_batch != nil);
                        uint32_t tg_acc = 0u;
                        for (uint32_t k = 0u; k < np && can_fuse; ++k) {
                            tg_acc += use_xh
                                ? ((c->count <= 5u) ? ((mp.rows[k] + 7u) / 8u) : ((mp.rows[k] + 3u) / 4u))
                                : (use_multi_batch ? ((mp.rows[k] + 7u) / 8u) : ((mp.rows[k] + 15u) / 16u));
                            mp.tg_end[k] = tg_acc;
                        }
                        mp.total_tg_x = tg_acc;
                        if (tg_acc == 0u) can_fuse = false;
                        if (can_fuse && (c->flags & 4u) != 0u && c->count == 1u) {
                            id<MTLBuffer> cw = ops_buf(c->b[3]);
                            id<MTLBuffer> cs = ops_buf(c->b[4]);
                            id<MTLBuffer> rs = ops_buf(c->b[5]);
                            id<MTLBuffer> cd = ops_buf(c->b[6]);
                            if (!cw || !cs || cw.gpuAddress == 0 || cs.gpuAddress == 0) {
                                can_fuse = false;
                            } else {
                                mp.has_conv = 1u;
                                mp.conv_w_addr = cw.gpuAddress + c->b[3].off;
                                mp.conv_state_addr = cs.gpuAddress + c->b[4].off;
                                if ((c->flags & 8u) != 0u && rs && rs.gpuAddress != 0) {
                                    mp.has_resid = 1u;
                                    mp.resid_addr = rs.gpuAddress + c->b[5].off;
                                }
                                if ((c->flags & 16u) != 0u && rs && cd && rs.gpuAddress != 0 && cd.gpuAddress != 0) {
                                    mp.has_copy = 1u;
                                    mp.resid_addr = rs.gpuAddress + c->b[5].off;
                                    mp.copy_dst_addr = cd.gpuAddress + c->b[6].off;
                                }
                            }
                        }
                    }
                    if (can_fuse) {
                        for (uint32_t k = 0u; k < np; ++k) {
                            [enc useResource:xbufs[k] usage:MTLResourceUsageRead];
                            if (gbufs[k]) [enc useResource:gbufs[k] usage:MTLResourceUsageRead];
                            if (nbufs[k]) [enc useResource:nbufs[k] usage:MTLResourceUsageRead];
                            [enc useResource:wbufs[k] usage:MTLResourceUsageRead];
                            [enc useResource:ybufs[k] usage:MTLResourceUsageWrite];
                        }
                        if (mp.has_conv) {
                            [enc useResource:ops_buf(c->b[3]) usage:MTLResourceUsageRead];
                            [enc useResource:ops_buf(c->b[4]) usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                            if (mp.has_resid || mp.has_copy) [enc useResource:ops_buf(c->b[5]) usage:MTLResourceUsageRead];
                            if (mp.has_copy) [enc useResource:ops_buf(c->b[6]) usage:MTLResourceUsageWrite];
                        }
                        if (use_xh) {
                            [enc setComputePipelineState:st->multi_prep_xh];
                            [enc setBuffer:xh offset:c->b[1].off atIndex:0];
                            [enc setBuffer:xs offset:c->b[2].off atIndex:1];
                            [enc setBytes:&pp length:sizeof(pp) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(c->count, pp.n_streams, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            mp.xh_addr = xh.gpuAddress + c->b[1].off;
                            mp.xsum_addr = xs.gpuAddress + c->b[2].off;
                            [enc useResource:xh usage:MTLResourceUsageRead];
                            [enc useResource:xs usage:MTLResourceUsageRead];
                            [enc setComputePipelineState:st->affine4_multi_batch_n[c->count - 2u]];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:0];
                            [enc dispatchThreadgroups:MTLSizeMake(mp.total_tg_x, 1u, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            [enc setComputePipelineState:use_multi_batch ? st->affine4_multi_batch : st->affine4_multi_decode];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:0];
                            [enc dispatchThreadgroups:MTLSizeMake(mp.total_tg_x, use_multi_batch ? 1u : c->count, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                    } else {
                        bool prev_quant_scratch = false;
                        for (uint32_t k = 0u; k < np; ++k) {
                            const Projection *pj = &extra_projs[start_idx + k];
                            bool uses_qscratch = (pj->layout.quant_fmt != 0u && c->count >= 8u);
                            if (is_conc && uses_qscratch && prev_quant_scratch) {
                                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            }
                            OpsBuf xb_s = has_eb ? extra_bufs[bstart + k * 4u + 0u] : c->b[0];
                            OpsBuf yb_s = has_eb ? extra_bufs[bstart + k * 4u + 3u] : c->b[3u + k];
                            id<MTLBuffer> xb = ops_buf(xb_s) ?: xf_def;
                            id<MTLBuffer> yb = ops_buf(yb_s);
                            if (!ops_encode_proj(linear, st, enc, pj,
                                                 xb, xb_s.off, xh, c->b[1].off, xs, c->b[2].off,
                                                 yb, yb_s.off, c->count, use_nax)) {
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
                case OpsOpQrClipScale: {
                    [enc setComputePipelineState:st->qr_clip_scale];
                    [enc setBuffer:ops_buf(c->b[0]) offset:c->b[0].off atIndex:0];
                    [enc setBuffer:ops_buf(c->b[1]) offset:c->b[1].off atIndex:1];
                    [enc setBuffer:ops_buf(c->b[2]) offset:c->b[2].off atIndex:2];
                    [enc setBuffer:ops_buf(c->b[3]) offset:c->b[3].off atIndex:3];
                    [enc setBytes:&c->p.qr_clip length:sizeof(c->p.qr_clip) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(c->p.qr_clip.nq, c->p.qr_clip.count, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    break;
                }
                case OpsOpShortConv: {
                    id<MTLBuffer> x = ops_buf(c->b[0]);
                    id<MTLBuffer> w = ops_buf(c->b[1]);
                    id<MTLBuffer> s = ops_buf(c->b[2]);
                    id<MTLBuffer> r = ops_buf(c->b[3]) ?: x;
                    id<MTLBuffer> o = ops_buf(c->b[4]);
                    id<MTLBuffer> hb = (c->p.conv.save_hist != 0u && c->b[5].buf) ? ops_buf(c->b[5]) : o;
                    size_t hb_off = (c->p.conv.save_hist != 0u && c->b[5].buf) ? c->b[5].off : 0;
                    if (c->p.conv.count >= 16u && c->p.conv.save_hist == 0u && st->short_conv_par && st->short_conv_state) {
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
                        [enc setBuffer:hb offset:hb_off atIndex:6];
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
                    id<MTLBuffer> hb = (c->p.conv.save_hist != 0u && c->b[5].buf) ? ops_buf(c->b[5]) : o;
                    size_t hb_off = (c->p.conv.save_hist != 0u && c->b[5].buf) ? c->b[5].off : 0;
                    if (c->p.conv.count >= 16u && c->p.conv.save_hist == 0u && st->dyn_short_conv_par && st->short_conv_state) {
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
                        [enc setBuffer:hb offset:hb_off atIndex:6];
                        [enc dispatchThreads:MTLSizeMake(c->p.conv.channels, 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)c->p.conv.channels), 1, 1)];
                    }
                    break;
                }
                case OpsOpAttnResidual: {
                    id<MTLBuffer> blks = ops_buf(c->b[0]);
                    id<MTLBuffer> part = ops_buf(c->b[1]) ?: blks;
                    id<MTLBuffer> q    = ops_buf(c->b[2]);
                    id<MTLBuffer> out0 = ops_buf(c->b[3]);
                    bool use_fast = (st->attn_residual_fast != nil && c->p.attn_res.count <= 8u &&
                                     (c->p.attn_res.dim & 3u) == 0u && c->p.attn_res.n_queries <= 4u &&
                                     out0 != nil && out0.gpuAddress != 0 &&
                                     ((c->flags & 3u) != 0u || c->p.attn_res.n_queries > 1u));
                    if (use_fast) {
                        OpsAttnResFastParams fp = {0};
                        fp.count = c->p.attn_res.count;
                        fp.dim = c->p.attn_res.dim;
                        fp.n_blocks = c->p.attn_res.n_blocks;
                        fp.has_partial = c->p.attn_res.has_partial;
                        fp.n_queries = c->p.attn_res.n_queries;
                        fp.normalize_values = c->p.attn_res.normalize_values;
                        fp.pre_normalized = c->p.attn_res.pre_normalized;
                        fp.eps = c->p.attn_res.eps;
                        fp.has_norm = (c->flags & 1u) != 0u ? 1u : 0u;
                        fp.norm_eps = (c->bytes != 0ull) ? *(const float *)&c->bytes : c->p.attn_res.eps;
                        uint64_t q_stride = (uint64_t)fp.count * fp.dim * 4ull;
                        for (uint32_t qi = 0u; qi < fp.n_queries; ++qi) {
                            id<MTLBuffer> ob = ((c->flags & 2u) != 0u && c->b[3u + qi].buf) ? ops_buf(c->b[3u + qi]) : out0;
                            uint64_t ooff = ((c->flags & 2u) != 0u && c->b[3u + qi].buf)
                                ? c->b[3u + qi].off : (c->b[3].off + qi * q_stride);
                            fp.out_addr[qi] = ob.gpuAddress + ooff;
                            [enc useResource:ob usage:MTLResourceUsageWrite];
                            if (fp.has_norm) {
                                id<MTLBuffer> gb = ops_buf(c->b[7u + qi]);
                                if (gb && gb.gpuAddress != 0) {
                                    fp.gamma_addr[qi] = gb.gpuAddress + c->b[7u + qi].off;
                                    [enc useResource:gb usage:MTLResourceUsageRead];
                                }
                            }
                        }
                        [enc setComputePipelineState:st->attn_residual_fast];
                        [enc setBuffer:blks offset:c->b[0].off atIndex:0];
                        [enc setBuffer:part offset:c->b[1].buf ? c->b[1].off : 0 atIndex:1];
                        [enc setBuffer:q offset:c->b[2].off atIndex:2];
                        [enc setBytes:&fp length:sizeof(fp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(fp.count, fp.n_queries, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc setComputePipelineState:st->attn_residual];
                        [enc setBuffer:blks offset:c->b[0].off atIndex:0];
                        [enc setBuffer:part offset:c->b[1].buf ? c->b[1].off : 0 atIndex:1];
                        [enc setBuffer:q offset:c->b[2].off atIndex:2];
                        [enc setBuffer:out0 offset:c->b[3].off atIndex:3];
                        [enc setBytes:&c->p.attn_res length:sizeof(c->p.attn_res) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(c->p.attn_res.count, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    break;
                }
                case OpsOpMsgCtrlDownBatch: {
                    uint32_t nc = c->aux_u32 & 0xFFu;
                    uint32_t pstart = c->aux_u32 >> 8;
                    if (nc == 0u || nc > 3u || !extra_projs || (size_t)pstart + nc > extra_count) {
                        [enc endEncoding];
                        report(error, capacity, @"OpsMsgCtrlDownBatch invalid slice");
                        return false;
                    }
                    OpsMsgCtrlDownParams mp = {0};
                    mp.n_ctrls = nc;
                    mp.hidden = c->p.norm.dim;
                    mp.rank = c->p.norm.count;
                    mp.eps = c->p.norm.eps;
                    mp.count = c->count ? c->count : 1u;
                    for (uint32_t k = 0u; k < nc; ++k) {
                        id<MTLBuffer> xb = ops_buf(c->b[k]);
                        id<MTLBuffer> mb = ops_buf(c->b[3u + k]);
                        id<MTLBuffer> hb = ops_buf(c->b[6u + k]);
                        id<MTLBuffer> nsq = ops_buf(c->b[9u + k]);
                        id<MTLBuffer> wb = nil;
                        size_t w_off = 0;
                        if (!xb || !mb || !hb || !ops_bind_bf16_raw(&extra_projs[pstart + k], &wb, &w_off)) {
                            [enc endEncoding];
                            report(error, capacity, @"OpsMsgCtrlDownBatch missing buffer");
                            return false;
                        }
                        [enc useResource:xb usage:MTLResourceUsageRead];
                        [enc useResource:mb usage:MTLResourceUsageRead];
                        [enc useResource:wb usage:MTLResourceUsageRead];
                        [enc useResource:hb usage:MTLResourceUsageWrite];
                        if (nsq) [enc useResource:nsq usage:MTLResourceUsageWrite];
                        mp.x_addr[k] = xb.gpuAddress + c->b[k].off;
                        mp.msg_addr[k] = mb.gpuAddress + c->b[3u + k].off;
                        mp.down_w_addr[k] = wb.gpuAddress + w_off;
                        mp.hid_addr[k] = hb.gpuAddress + c->b[6u + k].off;
                        mp.norm_sq_addr[k] = nsq ? (nsq.gpuAddress + c->b[9u + k].off) : 0ull;
                    }
                    [enc setComputePipelineState:st->msg_ctrl_down_batch];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake((mp.count == 1u) ? ((mp.rank + 1u) / 2u) : mp.rank, nc, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    break;
                }
                case OpsOpMsgGateBatch: {
                    uint32_t nc = c->aux_u32 & 0xFFu;
                    uint32_t pstart = c->aux_u32 >> 8;
                    if (nc == 0u || nc > 3u || !extra_projs || (size_t)pstart + nc * 2u > extra_count) {
                        [enc endEncoding];
                        report(error, capacity, @"OpsMsgGateBatch invalid slice");
                        return false;
                    }
                    OpsMsgGateBatchParams mp = {0};
                    mp.n_ctrls = nc;
                    mp.hidden = c->p.norm.dim;
                    mp.rank = c->p.norm.count;
                    mp.count = c->count ? c->count : 1u;
                    for (uint32_t k = 0u; k < nc; ++k) {
                        id<MTLBuffer> xb = ops_buf(c->b[k]);
                        id<MTLBuffer> mb = ops_buf(c->b[3u + k]);
                        id<MTLBuffer> hb = ops_buf(c->b[6u + k]);
                        id<MTLBuffer> ob = ops_buf(c->b[9u + k]);
                        id<MTLBuffer> fwb = nil, gwb = nil;
                        size_t fw_off = 0, gw_off = 0;
                        if (!xb || !mb || !hb || !ob ||
                            !ops_bind_bf16_raw(&extra_projs[pstart + k * 2u + 0u], &fwb, &fw_off) ||
                            !ops_bind_bf16_raw(&extra_projs[pstart + k * 2u + 1u], &gwb, &gw_off)) {
                            [enc endEncoding];
                            report(error, capacity, @"OpsMsgGateBatch missing buffer");
                            return false;
                        }
                        [enc useResource:xb usage:MTLResourceUsageRead];
                        [enc useResource:mb usage:MTLResourceUsageRead];
                        [enc useResource:hb usage:MTLResourceUsageRead];
                        [enc useResource:fwb usage:MTLResourceUsageRead];
                        [enc useResource:gwb usage:MTLResourceUsageRead];
                        [enc useResource:ob usage:MTLResourceUsageWrite];
                        mp.x_addr[k] = xb.gpuAddress + c->b[k].off;
                        mp.msg_addr[k] = mb.gpuAddress + c->b[3u + k].off;
                        mp.hid_addr[k] = hb.gpuAddress + c->b[6u + k].off;
                        mp.forget_w_addr[k] = fwb.gpuAddress + fw_off;
                        mp.gain_w_addr[k] = gwb.gpuAddress + gw_off;
                        mp.out_addr[k] = ob.gpuAddress + c->b[9u + k].off;
                    }
                    [enc setComputePipelineState:st->msg_gate_proj_apply_batch];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake((mp.hidden + 7u) / 8u, nc, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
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
                case OpsOpKvConvWrite: {
                    id<MTLBuffer> ki = ops_buf(c->b[0]);
                    id<MTLBuffer> vi = ops_buf(c->b[1]);
                    id<MTLBuffer> kc = ops_buf(c->b[2]);
                    id<MTLBuffer> vc = ops_buf(c->b[3]);
                    id<MTLBuffer> ks = ops_buf(c->b[4]) ?: kc;
                    id<MTLBuffer> vs = ops_buf(c->b[5]) ?: vc;
                    id<MTLBuffer> kw = ops_buf(c->b[6]);
                    id<MTLBuffer> vw = ops_buf(c->b[7]);
                    id<MTLBuffer> kst = ops_buf(c->b[8]);
                    id<MTLBuffer> vst = ops_buf(c->b[9]);
                    id<MTLBuffer> dkw = ops_buf(c->b[10]) ?: kw;
                    id<MTLBuffer> dvw = ops_buf(c->b[11]) ?: vw;
                    [enc setComputePipelineState:st->kv_conv_write];
                    [enc setBuffer:ki offset:c->b[0].off atIndex:0];
                    [enc setBuffer:vi offset:c->b[1].off atIndex:1];
                    [enc setBuffer:kc offset:c->b[2].off atIndex:2];
                    [enc setBuffer:vc offset:c->b[3].off atIndex:3];
                    [enc setBuffer:ks offset:c->b[4].buf ? c->b[4].off : 0 atIndex:4];
                    [enc setBuffer:vs offset:c->b[5].buf ? c->b[5].off : 0 atIndex:5];
                    [enc setBuffer:kw offset:c->b[6].off atIndex:6];
                    [enc setBuffer:vw offset:c->b[7].off atIndex:7];
                    [enc setBuffer:kst offset:c->b[8].off atIndex:8];
                    [enc setBuffer:vst offset:c->b[9].off atIndex:9];
                    [enc setBuffer:dkw offset:c->b[10].buf ? c->b[10].off : 0 atIndex:10];
                    [enc setBuffer:dvw offset:c->b[11].buf ? c->b[11].off : 0 atIndex:11];
                    [enc setBytes:&c->p.attn length:sizeof(c->p.attn) atIndex:12];
                    [enc dispatchThreadgroups:MTLSizeMake(c->p.attn.nk, 1, 1)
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
                    bool bidir = (ap.has_sink & 2u) != 0u;
                    uint32_t attend_len = (ap.sliding > 0u && qend > ap.sliding)
                        ? (bidir ? MIN(qend, ap.sliding + ap.count) : ap.sliding)
                        : qend;
                    if (ap.count <= 8u && attend_len > 16u && attend_len <= 256u &&
                        ap.head_dim <= 128u && (ap.head_dim & 3u) == 0u && st->attn_flash_1pass) {
                        uint32_t nsg = (attend_len <= 64u) ? 4u : 8u;
                        [enc setComputePipelineState:st->attn_flash_1pass];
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
                        [enc dispatchThreadgroups:MTLSizeMake(ap.nq, ap.count, 1)
                            threadsPerThreadgroup:MTLSizeMake(nsg * 32u, 1, 1)];
                    } else if (ap.count <= 8u && attend_len > 16u && ap.splits > 1u && pml && po) {
                        uint32_t eff_splits = (attend_len <= 32u) ? 4u : ((attend_len <= 128u) ? 8u : ((attend_len <= 512u) ? 16u : ap.splits));
                        if (eff_splits < ap.splits) ap.splits = eff_splits;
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
                    if (st->moe_route_128 && c->p.route.use_sigmoid != 0u &&
                        c->p.route.n_experts <= 128u && c->p.route.top_k <= 16u) {
                        [enc setComputePipelineState:st->moe_route_128];
                        [enc setBuffer:lg offset:c->b[0].off atIndex:0];
                        [enc setBuffer:bi offset:c->b[1].buf ? c->b[1].off : 0 atIndex:1];
                        [enc setBuffer:ids offset:c->b[2].off atIndex:2];
                        [enc setBuffer:wts offset:c->b[3].off atIndex:3];
                        [enc setBytes:&c->p.route length:sizeof(c->p.route) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(c->p.route.count, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        [enc setComputePipelineState:st->moe_route];
                        [enc setBuffer:lg offset:c->b[0].off atIndex:0];
                        [enc setBuffer:bi offset:c->b[1].buf ? c->b[1].off : 0 atIndex:1];
                        [enc setBuffer:ids offset:c->b[2].off atIndex:2];
                        [enc setBuffer:wts offset:c->b[3].off atIndex:3];
                        [enc setBytes:&c->p.route length:sizeof(c->p.route) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(c->p.route.count, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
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
                    bool prep_xh = (!use_moe_nax && grid_buckets > 0u && sslots && bkts && sout &&
                                    mp.count <= 8u && (mp.hidden & 3u) == 0u &&
                                    c->b[10].buf != NULL && st->moe_prep_x_half != nil);
                    bool use_t4 = (prep_xh && mp.fixed_buckets == 0u &&
                                   st->moe_grouped_gate_up_t4 != nil && st->moe_grouped_down_t4 != nil);
                    mp.tile_m = use_moe_nax ? 64u : (use_t4 ? 4u : 8u);
                    bool sorted_slot_out = (gpu_buckets && use_moe_nax);
                    if (sorted_slot_out) mp.fuse_flags |= 32u;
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
                    }
                    if (prep_xh) {
                        id<MTLBuffer> xh_buf = ops_buf(c->b[10]);
                        id<MTLBuffer> gm_buf = ((mp.fuse_flags & 1u) != 0u && c->b[11].buf) ? ops_buf(c->b[11]) : xb;
                        size_t gm_off = ((mp.fuse_flags & 1u) != 0u && c->b[11].buf) ? c->b[11].off : 0;
                        [enc setComputePipelineState:st->moe_prep_x_half];
                        [enc setBuffer:xb offset:c->b[0].off atIndex:0];
                        [enc setBuffer:gm_buf offset:gm_off atIndex:1];
                        [enc setBuffer:xh_buf offset:c->b[10].off atIndex:2];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(mp.count, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        mp.fuse_flags |= 128u | 64u;
                    }
                    if ((gpu_buckets || prep_xh) && sslots && bkts && sout && is_conc) {
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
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

                            bool native_mxfp8 = (mp.fmt == 1u &&
                                                 st->moe_grouped_gate_up_mxfp8_nax != nil &&
                                                 st->moe_grouped_down_mxfp8_nax != nil);
                            [enc setComputePipelineState:native_mxfp8 ? st->moe_grouped_gate_up_mxfp8_nax
                                                                      : st->moe_grouped_gate_up_nax];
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

                            [enc setComputePipelineState:native_mxfp8 ? st->moe_grouped_down_mxfp8_nax
                                                                      : st->moe_grouped_down_nax];
                            [enc setBuffer:mid offset:c->b[4].off atIndex:0];
                            [enc setBuffer:sslots offset:c->b[7].off atIndex:1];
                            [enc setBuffer:wts offset:c->b[2].off atIndex:2];
                            [enc setBuffer:bkts offset:c->b[8].off atIndex:3];
                            [enc setBuffer:pl offset:c->b[3].off atIndex:4];
                            [enc setBuffer:sout offset:c->b[5].off atIndex:5];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                            [enc setBuffer:meta_bind offset:meta_off atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake((mp.hidden + 63u) / 64u, grid_buckets, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        } else {
                            id<MTLBuffer> gu_x = prep_xh ? ops_buf(c->b[10]) : xb;
                            size_t gu_x_off = prep_xh ? c->b[10].off : c->b[0].off;
                            [enc setComputePipelineState:use_t4 ? st->moe_grouped_gate_up_t4 : st->moe_grouped_gate_up];
                            [enc setBuffer:gu_x offset:gu_x_off atIndex:0];
                            [enc setBuffer:sslots offset:c->b[7].off atIndex:1];
                            [enc setBuffer:bkts offset:c->b[8].off atIndex:2];
                            [enc setBuffer:pl offset:c->b[3].off atIndex:3];
                            [enc setBuffer:mid offset:c->b[4].off atIndex:4];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                            [enc setBuffer:meta_bind offset:meta_off atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 15u) / 16u, grid_buckets, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                            [enc setComputePipelineState:use_t4 ? st->moe_grouped_down_t4 : st->moe_grouped_down];
                            [enc setBuffer:mid offset:c->b[4].off atIndex:0];
                            [enc setBuffer:sslots offset:c->b[7].off atIndex:1];
                            [enc setBuffer:wts offset:c->b[2].off atIndex:2];
                            [enc setBuffer:bkts offset:c->b[8].off atIndex:3];
                            [enc setBuffer:pl offset:c->b[3].off atIndex:4];
                            [enc setBuffer:sout offset:c->b[5].off atIndex:5];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                            [enc setBuffer:meta_bind offset:meta_off atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake((mp.hidden + 15u) / 16u, grid_buckets, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        }

                        if (!sorted_slot_out && (mp.fuse_flags & 64u) != 0u && (mp.fuse_flags & 2u) != 0u &&
                            st->moe_slot_reduce_conv != nil && extra_bufs && (size_t)c->bytes + 3u < extra_buf_count) {
                            OpsBuf cw_s = extra_bufs[(size_t)c->bytes + 0u];
                            OpsBuf cs_s = extra_bufs[(size_t)c->bytes + 1u];
                            OpsBuf rs_s = extra_bufs[(size_t)c->bytes + 2u];
                            OpsBuf hs_s = extra_bufs[(size_t)c->bytes + 3u];
                            id<MTLBuffer> cwb = ops_buf(cw_s);
                            id<MTLBuffer> csb = ops_buf(cs_s);
                            id<MTLBuffer> rsb = ((mp.fuse_flags & 4u) != 0u && rs_s.buf) ? ops_buf(rs_s) : out;
                            id<MTLBuffer> hsb = ((mp.fuse_flags & 256u) != 0u && hs_s.buf) ? ops_buf(hs_s) : out;
                            [enc setComputePipelineState:st->moe_slot_reduce_conv];
                            [enc setBuffer:sout offset:c->b[5].off atIndex:0];
                            [enc setBuffer:out offset:c->b[6].off atIndex:1];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:2];
                            [enc setBuffer:cwb offset:cw_s.off atIndex:3];
                            [enc setBuffer:csb offset:cs_s.off atIndex:4];
                            [enc setBuffer:rsb offset:((mp.fuse_flags & 4u) != 0u && rs_s.buf) ? rs_s.off : 0 atIndex:5];
                            [enc setBuffer:hsb offset:((mp.fuse_flags & 256u) != 0u && hs_s.buf) ? hs_s.off : 0 atIndex:6];
                            [enc dispatchThreads:MTLSizeMake(mp.hidden, 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)mp.hidden), 1, 1)];
                        } else {
                            uint32_t red_x = ((mp.hidden & 3u) == 0u) ? (mp.hidden >> 2) : mp.hidden;
                            [enc setComputePipelineState:st->moe_slot_reduce];
                            [enc setBuffer:sout offset:c->b[5].off atIndex:0];
                            [enc setBuffer:out offset:c->b[6].off atIndex:1];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:2];
                            [enc setBuffer:sslots offset:c->b[7].off atIndex:3];
                            [enc setBuffer:wts offset:c->b[2].off atIndex:4];
                            [enc dispatchThreads:MTLSizeMake(red_x, mp.count, 1)
                           threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)red_x), 1, 1)];
                        }
                    } else {
                        id<MTLBuffer> gb = ((mp.fuse_flags & 1u) != 0u && c->b[5].buf) ? ops_buf(c->b[5]) : xb;
                        size_t gb_off = ((mp.fuse_flags & 1u) != 0u && c->b[5].buf) ? c->b[5].off : 0;
                        id<MTLBuffer> nsq = ((mp.fuse_flags & 1u) != 0u && c->b[7].buf) ? ops_buf(c->b[7]) : xb;
                        size_t nsq_off = ((mp.fuse_flags & 1u) != 0u && c->b[7].buf) ? c->b[7].off : 0;
                        id<MTLBuffer> rl = xb;
                        size_t rl_off = 0;
                        id<MTLBuffer> rb = xb;
                        size_t rb_off = 0;
                        if ((mp.fuse_flags & 8u) != 0u && extra_bufs && (size_t)c->bytes + 1u < extra_buf_count) {
                            OpsBuf rl_s = extra_bufs[(size_t)c->bytes + 0u];
                            OpsBuf rb_s = extra_bufs[(size_t)c->bytes + 1u];
                            if (rl_s.buf) { rl = ops_buf(rl_s); rl_off = rl_s.off; }
                            if (rb_s.buf) { rb = ops_buf(rb_s); rb_off = rb_s.off; }
                        }
                        [enc setComputePipelineState:st->moe_gate_up_act];
                        [enc setBuffer:xb offset:c->b[0].off atIndex:0];
                        [enc setBuffer:ids offset:c->b[1].off atIndex:1];
                        [enc setBuffer:pl offset:c->b[3].off atIndex:2];
                        [enc setBuffer:mid offset:c->b[4].off atIndex:3];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:4];
                        [enc setBuffer:gb offset:gb_off atIndex:5];
                        [enc setBuffer:nsq offset:nsq_off atIndex:6];
                        [enc setBuffer:rl offset:rl_off atIndex:7];
                        [enc setBuffer:rb offset:rb_off atIndex:8];
                        [enc setBuffer:wts offset:c->b[2].off atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake((mp.inter + 15u) / 16u, mp.count * mp.top_k, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                        if (mp.top_k >= 1u && mp.top_k <= 8u && st->moe_down_combine_par) {
                            id<MTLBuffer> cw = ((mp.fuse_flags & 2u) != 0u && c->b[8].buf) ? ops_buf(c->b[8]) : out;
                            size_t cw_off = ((mp.fuse_flags & 2u) != 0u && c->b[8].buf) ? c->b[8].off : 0;
                            id<MTLBuffer> cs = ((mp.fuse_flags & 2u) != 0u && c->b[9].buf) ? ops_buf(c->b[9]) : out;
                            size_t cs_off = ((mp.fuse_flags & 2u) != 0u && c->b[9].buf) ? c->b[9].off : 0;
                            id<MTLBuffer> rs = ((mp.fuse_flags & 4u) != 0u && c->b[10].buf) ? ops_buf(c->b[10]) : out;
                            size_t rs_off = ((mp.fuse_flags & 4u) != 0u && c->b[10].buf) ? c->b[10].off : 0;
                            [enc setComputePipelineState:st->moe_down_combine_par];
                            [enc setBuffer:mid offset:c->b[4].off atIndex:0];
                            [enc setBuffer:ids offset:c->b[1].off atIndex:1];
                            [enc setBuffer:wts offset:c->b[2].off atIndex:2];
                            [enc setBuffer:pl offset:c->b[3].off atIndex:3];
                            [enc setBuffer:out offset:c->b[6].off atIndex:4];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                            [enc setBuffer:cw offset:cw_off atIndex:6];
                            [enc setBuffer:cs offset:cs_off atIndex:7];
                            [enc setBuffer:rs offset:rs_off atIndex:8];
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
                        id<MTLBuffer> lg_scratch = ops_buf(c->b[3]);
                        uint32_t xh_bytes = (c->proj.layout.cols * 2u + 255u) & ~255u;
                        uint32_t xs_bytes = (c->proj.layout.cols / 64u) * 4u;
                        if (st->affine4_batch_head_nax != nil && lg_scratch != nil &&
                            c->b[3].off + xh_bytes + xs_bytes <= lg_scratch.length) {
                            uint32_t G = c->proj.layout.cols / 64u;
                            uint32_t dims[2] = {1u, c->proj.layout.cols};
                            [enc setComputePipelineState:st->ops_f32_to_half_sum];
                            [enc setBuffer:xf offset:c->b[0].off atIndex:0];
                            [enc setBuffer:lg_scratch offset:c->b[3].off atIndex:1];
                            [enc setBuffer:lg_scratch offset:c->b[3].off + xh_bytes atIndex:2];
                            [enc setBytes:dims length:sizeof(dims) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                            OpsBatchHeadParams bp = {
                                1u, c->proj.layout.cols, lp.vocab, lp.unpadded_vocab,
                                0u, lp.softcap, tiles, 0u
                            };
                            [enc setComputePipelineState:st->affine4_batch_head_nax];
                            [enc setBuffer:lg_scratch offset:c->b[3].off atIndex:0];
                            [enc setBuffer:lg_scratch offset:c->b[3].off + xh_bytes atIndex:1];
                            [enc setBuffer:wb offset:w_off atIndex:2];
                            [enc setBuffer:wb offset:s_off atIndex:3];
                            [enc setBuffer:wb offset:b_off atIndex:4];
                            [enc setBuffer:wids offset:c->b[1].off atIndex:5];
                            [enc setBuffer:wvals offset:c->b[2].off atIndex:6];
                            [enc setBuffer:xf offset:0 atIndex:7];
                            [enc setBytes:&bp length:sizeof(bp) atIndex:8];
                            [enc dispatchThreadgroups:MTLSizeMake(tiles, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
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
                        }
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
                case OpsOpMixRmsNorm: {
                    [enc setComputePipelineState:st->mix_rms_norm];
                    [enc setBuffer:ops_buf(c->b[0]) offset:c->b[0].off atIndex:0];
                    [enc setBuffer:ops_buf(c->b[1]) offset:c->b[1].off atIndex:1];
                    [enc setBuffer:ops_buf(c->b[2]) offset:c->b[2].off atIndex:2];
                    [enc setBytes:&c->p.mix_norm length:sizeof(c->p.mix_norm) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(c->p.mix_norm.count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    break;
                }
                case OpsOpQkNormRope: {
                    id<MTLBuffer> xb = ops_buf(c->b[0]);
                    id<MTLBuffer> gb = ops_buf(c->b[1]) ?: xb;
                    [enc setComputePipelineState:st->qk_norm_rope];
                    [enc setBuffer:xb offset:c->b[0].off atIndex:0];
                    [enc setBuffer:gb offset:c->b[1].buf ? c->b[1].off : 0 atIndex:1];
                    [enc setBytes:&c->p.qk_rope length:sizeof(c->p.qk_rope) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(c->p.qk_rope.n_heads, c->p.qk_rope.count, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    break;
                }
                case OpsOpSwigluMul: {
                    uint32_t n4 = c->count;
                    [enc setComputePipelineState:st->swiglu_mul];
                    [enc setBuffer:ops_buf(c->b[0]) offset:c->b[0].off atIndex:0];
                    [enc setBuffer:ops_buf(c->b[1]) offset:c->b[1].off atIndex:1];
                    [enc setBuffer:ops_buf(c->b[2]) offset:c->b[2].off atIndex:2];
                    [enc setBytes:&n4 length:sizeof(n4) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(n4, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)n4), 1, 1)];
                    break;
                }
                case OpsOpAddResid: {
                    uint32_t n4 = c->count;
                    [enc setComputePipelineState:st->add_resid];
                    [enc setBuffer:ops_buf(c->b[0]) offset:c->b[0].off atIndex:0];
                    [enc setBuffer:ops_buf(c->b[1]) offset:c->b[1].off atIndex:1];
                    [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(n4, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)n4), 1, 1)];
                    break;
                }
                case OpsOpConvHist: {
                    id<MTLBuffer> stb = ops_buf(c->b[0]);
                    id<MTLBuffer> xb = ops_buf(c->b[1]) ?: stb;
                    id<MTLBuffer> hb = ops_buf(c->b[2]);
                    uint32_t ch4 = c->p.conv_hist.channels >> 2;
                    uint32_t rows = (c->p.conv_hist.mode == 0u) ? (3u + c->p.conv_hist.count) : 3u;
                    [enc setComputePipelineState:st->conv_hist];
                    [enc setBuffer:stb offset:c->b[0].off atIndex:0];
                    [enc setBuffer:xb offset:c->b[1].buf ? c->b[1].off : 0 atIndex:1];
                    [enc setBuffer:hb offset:c->b[2].off atIndex:2];
                    [enc setBytes:&c->p.conv_hist length:sizeof(c->p.conv_hist) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(ch4, rows, 1)
                   threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)ch4), 1, 1)];
                    break;
                }
                case OpsOpLmHeadBatch: {
                    OpsBatchHeadParams bp = c->p.batch_head;
                    id<MTLBuffer> xf = ops_buf(c->b[0]);
                    id<MTLBuffer> xh = ops_buf(c->b[1]);
                    id<MTLBuffer> xs = ops_buf(c->b[2]);
                    id<MTLBuffer> wids = ops_buf(c->b[3]) ?: xf;
                    id<MTLBuffer> wvals = ops_buf(c->b[4]) ?: xf;
                    id<MTLBuffer> lf16 = ops_buf(c->b[5]) ?: xf;
                    id<MTLBuffer> lfb = ops_buf(c->b[6]);
                    id<MTLBuffer> wb = nil;
                    size_t w_off = 0, s_off = 0, b_off = 0;
                    bool can_aff4 = (st->affine4_batch_head != nil && xf && xh && xs &&
                                     bp.count >= 1u && bp.count <= 8u &&
                                     c->proj.layout.quant_fmt == 0u && c->proj.layout.bits == 4u &&
                                     c->proj.layout.group == 64u && c->proj.layout.format == 2u &&
                                     bp.cols > 0u && bp.cols <= 4096u && (bp.cols & 63u) == 0u &&
                                     c->proj.rows >= bp.unpadded_vocab &&
                                     m5_bind_proj_direct(&c->proj, &wb, &w_off, &s_off, &b_off));
                    if (can_aff4) {
                        uint32_t G = bp.cols / 64u;
                        uint32_t dims[2] = {bp.count, bp.cols};
                        [enc setComputePipelineState:st->ops_f32_to_half_sum];
                        [enc setBuffer:xf offset:c->b[0].off atIndex:0];
                        [enc setBuffer:xh offset:c->b[1].off atIndex:1];
                        [enc setBuffer:xs offset:c->b[2].off atIndex:2];
                        [enc setBytes:dims length:sizeof(dims) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(G, bp.count, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                        uint32_t tiles = (bp.unpadded_vocab + 511u) / 512u;
                        if (bp.n_tiles < tiles) bp.n_tiles = tiles;
                        bool use_head_nax = (st->affine4_batch_head_nax != nil);
                        [enc setComputePipelineState:use_head_nax ? st->affine4_batch_head_nax : st->affine4_batch_head];
                        [enc setBuffer:xh offset:c->b[1].off atIndex:0];
                        [enc setBuffer:xs offset:c->b[2].off atIndex:1];
                        [enc setBuffer:wb offset:w_off atIndex:2];
                        [enc setBuffer:wb offset:s_off atIndex:3];
                        [enc setBuffer:wb offset:b_off atIndex:4];
                        [enc setBuffer:wids offset:c->b[3].buf ? c->b[3].off : 0 atIndex:5];
                        [enc setBuffer:wvals offset:c->b[4].buf ? c->b[4].off : 0 atIndex:6];
                        [enc setBuffer:lf16 offset:c->b[5].buf ? c->b[5].off : 0 atIndex:7];
                        [enc setBytes:&bp length:sizeof(bp) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(tiles, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(use_head_nax ? 128 : 256, 1, 1)];
                    } else {
                        if (!lfb) {
                            [enc endEncoding];
                            report(error, capacity, @"OpsLmHeadBatch fallback requires logits buffer");
                            return false;
                        }
                        uint32_t tiles = (bp.unpadded_vocab + 511u) / 512u;
                        for (uint32_t t = 0u; t < bp.count; ++t) {
                            if (!ops_encode_proj(linear, st, enc, &c->proj,
                                                 xf, c->b[0].off + (size_t)t * bp.cols * 4u,
                                                 nil, 0, nil, 0,
                                                 lfb, c->b[6].off, 1u, false)) {
                                [enc endEncoding];
                                report(error, capacity, @"OpsLmHeadBatch fallback projection failed");
                                return false;
                            }
                            if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            if (bp.write_f16 != 0u) {
                                uint32_t nv = bp.unpadded_vocab;
                                [enc setComputePipelineState:st->f32_to_f16];
                                [enc setBuffer:lfb offset:c->b[6].off atIndex:0];
                                [enc setBuffer:lf16 offset:c->b[5].off + (size_t)t * nv * 2u atIndex:1];
                                [enc setBytes:&nv length:sizeof(nv) atIndex:2];
                                [enc dispatchThreads:MTLSizeMake(nv, 1, 1)
                               threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)nv), 1, 1)];
                            } else {
                                OpsLogitParams lp = {bp.vocab, bp.unpadded_vocab, bp.softcap};
                                [enc setComputePipelineState:st->logit_softcap_greedy];
                                [enc setBuffer:lfb offset:c->b[6].off atIndex:0];
                                [enc setBuffer:wids offset:c->b[3].off + (size_t)t * bp.n_tiles * 4u atIndex:1];
                                [enc setBuffer:wvals offset:c->b[4].off + (size_t)t * bp.n_tiles * 4u atIndex:2];
                                [enc setBytes:&lp length:sizeof(lp) atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake(tiles, 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            }
                            if (is_conc && t + 1u < bp.count) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        }
                    }
                    break;
                }
                case OpsOpDsparkStep: {
                    OpsDsparkStepParams dp = c->p.dspark;
                    uint32_t bstart = (uint32_t)c->bytes;
                    if (!extra_bufs || (size_t)bstart + 5u >= extra_buf_count) {
                        [enc endEncoding];
                        report(error, capacity, @"OpsDsparkStep missing extra buffers");
                        return false;
                    }
                    // 1) RNN step: state_in -> (state_out, latent_out)
                    [enc setComputePipelineState:st->dspark_rnn_step];
                    [enc setBuffer:ops_buf(c->b[0]) offset:c->b[0].off atIndex:0];
                    [enc setBuffer:ops_buf(c->b[1]) offset:c->b[1].off atIndex:1];
                    [enc setBuffer:ops_buf(c->b[2]) offset:c->b[2].off atIndex:2];
                    [enc setBuffer:ops_buf(c->b[3]) offset:c->b[3].off atIndex:3];
                    [enc setBuffer:ops_buf(c->b[4]) offset:c->b[4].off atIndex:4];
                    [enc setBuffer:ops_buf(c->b[5]) offset:c->b[5].off atIndex:5];
                    [enc setBuffer:ops_buf(c->b[6]) offset:c->b[6].off atIndex:6];
                    [enc setBuffer:ops_buf(c->b[7]) offset:c->b[7].off atIndex:7];
                    [enc setBuffer:ops_buf(c->b[8]) offset:c->b[8].off atIndex:8];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(dp.rank, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    // 2) Folded INT8 GEMV + base_logits + fold_bias + softcap + tile argmax
                    OpsBuf eb_bl = extra_bufs[bstart + 0u];
                    OpsBuf eb_fw = extra_bufs[bstart + 1u];
                    OpsBuf eb_fs = extra_bufs[bstart + 2u];
                    OpsBuf eb_fb = extra_bufs[bstart + 3u];
                    OpsBuf eb_wi = extra_bufs[bstart + 4u];
                    OpsBuf eb_wv = extra_bufs[bstart + 5u];
                    uint32_t tiles = (dp.unpadded_vocab + 511u) / 512u;
                    dp.n_tiles = tiles;
                    [enc setComputePipelineState:st->dspark_fold_argmax];
                    [enc setBuffer:ops_buf(eb_bl) offset:eb_bl.off atIndex:0];
                    [enc setBuffer:ops_buf(c->b[8]) offset:c->b[8].off atIndex:1];
                    [enc setBuffer:ops_buf(eb_fw) offset:eb_fw.off atIndex:2];
                    [enc setBuffer:ops_buf(eb_fs) offset:eb_fs.off atIndex:3];
                    [enc setBuffer:ops_buf(eb_fb) offset:eb_fb.off atIndex:4];
                    [enc setBuffer:ops_buf(eb_wi) offset:eb_wi.off atIndex:5];
                    [enc setBuffer:ops_buf(eb_wv) offset:eb_wv.off atIndex:6];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(tiles, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    if (is_conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    // 3) Single-TG tile argmax finalizer -> tok_seq[step + 1]
                    [enc setComputePipelineState:st->argmax_reduce_to_tok];
                    [enc setBuffer:ops_buf(eb_wi) offset:eb_wi.off atIndex:0];
                    [enc setBuffer:ops_buf(eb_wv) offset:eb_wv.off atIndex:1];
                    [enc setBuffer:ops_buf(c->b[1]) offset:c->b[1].off atIndex:2];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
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
                uint32_t cat = (c->op < 30u) ? c->op : 30u;
                if (c->op == OpsOpProject && c->proj.layout.bits == 0u) cat = 31u;
                if (c->op == OpsOpMoeRun && c->p.moe.fmt == 1u) cat = 32u;
                prof_gpu_ms[cat] += dt;
                prof_cnt[cat] += 1u;
            }
        }

        if (step_prof) {
            static const char *kCatNames[33] = {
                "RmsNorm", "PrepHalfSum", "Project(Q)", "L2ClipScale",
                "ShortConv", "DynShortConv", "AttnResidual", "MsgPairNorm",
                "MsgGateApply", "SigmoidGate", "KvWrite", "AttnFlash",
                "MoeRoute", "MoeRun(NVFP4)", "CopyBuf", "LogitGreedy",
                "MsgGateProjApply", "ProjectMulti", "LmHeadGreedy",
                "QrClipScale", "KvConvWrite", "MsgCtrlDownBatch", "MsgGateBatch",
                "MixRmsNorm", "QkNormRope", "SwigluMul", "AddResid",
                "ConvHist", "LmHeadBatch", "DsparkStep",
                "Other", "Project(BF16)", "MoeRun(MXFP8)"
            };
            double tot = 0.0;
            for (int k = 0; k < 33; ++k) tot += prof_gpu_ms[k];
            uint32_t tok_n = (cmds[0].op == OpsOpRmsNorm) ? cmds[0].p.norm.count : 0u;
            fprintf(stderr, "=== [ops-prof2] tokens=%u cmds=%zu total_gpu=%.2fms ===\n", tok_n, cmd_count, tot);
            for (int k = 0; k < 33; ++k) {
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
