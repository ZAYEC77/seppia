#include "kernels/common/arch.cuh"

#if defined(__CUDA_ARCH__) && !SEPPIA_HAS_SM120_FAMILY
#error "gqa_prefill_sparse_120a.cu requires sm_120a, sm_121a, or sm_120f"
#endif

#define SEPPIA_GQA_FP8TC_NS sm120a
#include "kernels/attn/gqa_prefill_sparse_fp8tc.cuh"

namespace seppia::kernels::attn::detail {

void launch_gqa_prefill_sparse_grouped_u8_fp8tc_120a(const GqaPrefill& args, int dense_tokens,
                                                     int sparse_tokens, int kv_len, int gate_hs,
                                                     int gate_rs, float scale_log2e,
                                                     cudaStream_t stream) {
    sm120a::launch_fp8tc_impl(args, dense_tokens, sparse_tokens, kv_len, gate_hs, gate_rs,
                              scale_log2e, stream);
}

}  // namespace seppia::kernels::attn::detail
