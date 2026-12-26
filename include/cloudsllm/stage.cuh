#pragma once
#include "cloudsllm/dcp.cuh"

namespace cloudsllm::dcp {
// Host address is the UVA device alias of an immutable pinned page. A page
// contains this rank's eight positions for every layer, KV then index keys.
struct PageCopy {
    uint8_t* host;
    int frame;
    int reserved;
};
static_assert(sizeof(PageCopy)==16);
inline constexpr int layer_bytes=8*(kv_dim+index_dim*2);
extern "C" cudaError_t cloudsllm_stage(uint8_t* values, bf* keys, int rows, int layers,
                                      const PageCopy* moves, int count, bool load,
                                      cudaStream_t stream);
} // namespace cloudsllm::dcp
