#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace cloudsllm::ops {
using bf = __nv_bfloat16;
struct Mix {
    const bf* residual[9];
    int count;
    const float* query;
    const bf* gamma;
    bf* mixed;  // optional, before the layer norm
    bf* normalized;
};
cudaError_t mix_norm(Mix inputs, int rows, cudaStream_t stream);
// Diagnostic entry point; switches only the residual block kernel.
cudaError_t mix_norm_cached(Mix inputs, int rows, cudaStream_t stream);
cudaError_t situ(const bf* gate_up, bf* out, int rows, int width, cudaStream_t stream);
cudaError_t normalize(const void* input, bool fp32, const bf* gamma, bf* out,
                      int rows, int width, int stride, cudaStream_t stream);
} // namespace cloudsllm::ops
