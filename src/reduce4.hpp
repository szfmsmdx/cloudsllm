#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace cloudsllm::reduce4 {
using bf = __nv_bfloat16;

// One ordered stream per rank. Same arguments (except rank and pointers)
// across the TP8 communicator. 562 MiB symmetric storage, final 2 MiB
// zeroed once at startup. The first rows*7168 BF16s are updated in place.
// Optional, common prefix points outside the input. For post-attention
// mixing, add the prefix only AFTER rounding the AllReduce to BF16.
// Saved, if supplied, is a separate local [rows/8,7168] contiguous shard.
cudaError_t sum(bf* base, bf* multicast, int rows, int rank, int blocks,
                const bf* prefix, bf* saved, cudaStream_t stream);
} // namespace cloudsllm::reduce4
