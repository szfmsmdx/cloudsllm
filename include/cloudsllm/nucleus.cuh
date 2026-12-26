#pragma once

#include <cuda_runtime.h>
#include <cstddef>

namespace cloudsllm::nucleus {

// Exact top-p=0.95 cutoff on contiguous FP32 softmax rows [rows,vocab].
// Valid shapes: 1..240 rows and 1..163840 tokens per row. Input values must
// be finite, nonnegative probabilities from a row-normalized softmax.
// The caller owns the aligned device workspace and FP32 cutoff [rows].
extern "C" std::size_t cloudsllm_nucleus_workspace(int rows, int vocab);
extern "C" cudaError_t cloudsllm_nucleus_cutoff(
    const float* probabilities, float* cutoff, int rows, int vocab,
    void* workspace, std::size_t bytes, cudaStream_t stream);

}  // namespace cloudsllm::nucleus
