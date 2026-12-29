#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace cloudsllm {
// Each argument is contiguous on the current CUDA device. logits [rows,896]
// and bias [896] are FP32 and 16-byte aligned. The [rows,16] outputs have
// globally indexed, descending topk IDs and normalized uncorrected weights.
extern "C" cudaError_t cloudsllm_router3(int rows, const float* logits,
    const float* bias, float* weights, std::int64_t* ids, cudaStream_t stream);
}
