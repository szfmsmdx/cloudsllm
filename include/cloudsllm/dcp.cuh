#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace cloudsllm::dcp {
using bf = __nv_bfloat16;
inline constexpr int ranks = 8;
inline constexpr int kv_dim = 576, index_dim = 128, num_heads = 32, top_k = 2048;

struct Layout {
    const int* pages;        // [B,columns] logical 64-token page -> physical page
    const int* lengths;      // device, [B], committed before this step
    int columns, batch, steps;
    int rows;                // rows per rank (physical pages * 8)
    int local_span;          // ceil(max visible / 64) * 8
    int rank;
};
struct Peers {
    const uint8_t* kv[ranks];  // this layer, local and imported IPC pointers
};

cudaError_t store(Layout map, const bf* kv, const bf* keys, uint8_t* values,
                  bf* index, cudaStream_t stream);
cudaError_t score(Layout map, const bf* q, const bf* weights, const bf* index,
                  float* scores, cudaStream_t stream);
cudaError_t score_tiled(Layout map, const bf* q, const bf* weights, const bf* index,
                        float* scores, cudaStream_t stream);
// Experimental groups 4/8/5 use 32 keys per warp. Mode 16 uses eight
// queries and 16 keys to reduce register pressure. Other cases fall back.
cudaError_t score_reuse(Layout map, const bf* q, const bf* weights, const bf* index,
                        float* scores, cudaStream_t stream, int group);
// top indices encoded as (peer * local_span + position / 8), or -1 when masked.
// Unpack selected rows for this rank's contiguous query slice.
cudaError_t gather(Layout map, Peers peers, const int64_t* selected, int count,
                   int first, int n, bf* out, cudaStream_t stream);
} // namespace cloudsllm::dcp
