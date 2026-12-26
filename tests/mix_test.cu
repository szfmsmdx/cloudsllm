#include "cloudsllm/ops.cuh"

// Standalone baseline/candidate calls share descriptor and current stream.
extern "C" cudaError_t cloudsllm_test_mix(cloudsllm::ops::Mix a,int rows,
                                          bool cached,cudaStream_t stream) {
    return cached ? cloudsllm::ops::mix_norm_cached(a,rows,stream)
                  : cloudsllm::ops::mix_norm(a,rows,stream);
}
