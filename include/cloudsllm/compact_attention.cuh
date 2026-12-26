#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace cloudsllm::dcp {

// Contiguous CUDA tensors, with absorbed, selected and context 16-byte aligned.
// invalid[row,key] == true excludes the key for
// all 96 heads. Entirely masked rows produce exact zeros. No allocations.
// rows in [1,256], count in [1,2048]. Keys contain values in columns 0..511.
extern "C" cudaError_t compact_attention(
    const __nv_bfloat16* absorbed,  // [rows,96,576]
    const __nv_bfloat16* selected,  // [rows,count,576]
    const bool* invalid,            // [rows,count]
    __nv_bfloat16* context,         // [rows,96,512]
    int rows, int count, cudaStream_t stream = nullptr);

// Alternative between two cuBLAS BMMs. Replaces raw BF16 logits in place
// with BF16 probabilities after scaling, masking and FP32 softmax.
extern "C" cudaError_t compact_softmax(
    __nv_bfloat16* scores,          // [rows,96,count]
    const bool* invalid, int rows, int count, cudaStream_t stream = nullptr);

} // namespace cloudsllm::dcp
