#pragma once

#include <cuda_runtime.h>
#include <cstddef>

namespace cloudsllm::reduce {
inline constexpr int ranks = 8, max_blocks = 128, threads = 256;
inline constexpr std::size_t prefix = max_blocks * 256;
inline constexpr std::size_t max_capacity = 1u << 30;

// One dedicated cudaMalloc allocation per rank. All mappings are valid in the
// calling context. Zero [0,prefix) exactly once, before exchanging handles.
// Each call uses the same workspace on all eight ranks, in identical stream
// order. Never launch concurrent reductions against the same set of buffers.
struct Peers {
    void* base[ranks]{};
    int rank{};
};

// One vector is 16 bytes. All original values accumulate in FP32, including
// BF16 inputs. No graph-specific pointer registration or host epoch is needed.
cudaError_t launch(Peers peers, void* x, std::size_t bytes, bool bf16, cudaStream_t stream);

}  // namespace cloudsllm::reduce
