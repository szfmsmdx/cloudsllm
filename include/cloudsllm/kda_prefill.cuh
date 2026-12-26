#pragma once

#include "cloudsllm/kda.cuh"
#include <cstddef>

namespace cloudsllm::kda {

// Chunked prefill only. Pass distinct physical state slots, a null journal,
// and a reusable 16-byte aligned device workspace on the calling stream.
// Vector loads require 16-byte alignment for conv, dt_bias and norm, plus
// 8-byte alignment for q,k,v,f,g, history and output.
// This path uses BF16 MMA with FP32 state accumulation, so it is numerically
// close to, but not bit-identical with, the serial recurrence.
extern "C" std::size_t cloudsllm_kda_workspace(int batch, int steps, int heads);
extern "C" cudaError_t cloudsllm_kda_prefill(Arguments args, void* workspace,
                                            std::size_t bytes, cudaStream_t stream);

// Optional TP8 B=1 T=2048/4096 prefill, same workspace size. q, k, v,
// g point to the four fields of the same contiguous [B,T,4,H,D] GEMM
// result. All other buffers including f and output retain their old layouts.
extern "C" cudaError_t cloudsllm_kda_packed(Arguments args, void* workspace,
                                           std::size_t bytes, cudaStream_t stream);

}  // namespace cloudsllm::kda
