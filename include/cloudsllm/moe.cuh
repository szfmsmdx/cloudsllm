#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace cloudsllm::moe {

inline constexpr int hidden = 3584, intermediate = 3072, topk = 16, experts = 896;
inline constexpr std::size_t elements = hidden * intermediate;
inline constexpr std::size_t per_expert = 3 * elements;

// One local shard of a layer. Input is the latent routed-expert activation.
// Row-major w1 [3072,3584], w2 [3584,3072], w3 [3072,3584] for each expert.
// All pointers are device pointers, naturally aligned to at least 16 bytes.
struct Arguments {
    const std::uint8_t* packed;      // [local_experts,3,elements/2], lower nibble first
    const std::uint8_t* scales;      // [local_experts,3,elements/32], finite E8M0
    const __nv_bfloat16* input;      // [tokens,hidden]
    const int* expert_ids;          // [tokens,16], local index or -1 for remote
    const float* routing;           // [tokens,16], normalized by caller
    const int* order;               // optional permutation of [0,tokens*16)
    __nv_bfloat16* activated;        // scratch [tokens,16,intermediate]
    float* projected;               // scratch [tokens,16,hidden]
    float* output;                  // [tokens,hidden]
};

// The caller keeps buffers alive until the stream completes. No allocations.
cudaError_t run(Arguments args, int tokens, cudaStream_t stream = nullptr);
cudaError_t run_scalar(Arguments args, int tokens, cudaStream_t stream = nullptr);
// EP2 x TP4. Each of 448 local experts owns 768 W1/W3 rows and the
// corresponding 768 W2 columns. The caller all-reduces the partial outputs.
cudaError_t run_tp4(Arguments args, int tokens, cudaStream_t stream = nullptr);

// Device scratch for the tensor-core implementation. Each token's top-k list
// must contain distinct local expert indices. Multiple remote -1s are allowed.
struct RoutingPlan {
    int size;
    int counts[experts];
    int routes[experts][240];
    int tiles[experts + 240 * topk / 8][8];
};
cudaError_t run_grouped(Arguments args, int tokens, int local_experts, RoutingPlan* plan,
                        cudaStream_t stream = nullptr);
cudaError_t run_grouped_tp4(Arguments args, int tokens, RoutingPlan* plan,
                            cudaStream_t stream = nullptr);

// Wider expert tiles reuse unpacked weights across up to 32 assignments.
// Only valid for EP2 x TP4. This variant builds its own ordering on device.
inline constexpr int max_wide_tokens = 2048;
struct WideRoutingPlan {
    static constexpr int capacity = max_wide_tokens;
    int size;
    int counts[experts / 2];
    int routes[experts / 2][max_wide_tokens];
    int tiles[experts / 2 + max_wide_tokens * topk / 32];
};
cudaError_t run_wide_tp4(Arguments args, int tokens, WideRoutingPlan* plan,
                         cudaStream_t stream = nullptr);

// Reorder one or more TP4 experts once, with separate input/output buffers.
// Sizes are unchanged. All three variants below consume this layout.
cudaError_t prepare_tp4(const std::uint8_t* packed, const std::uint8_t* scales,
                        std::uint8_t* tiled, std::uint8_t* tiled_scales,
                        int expert_count, cudaStream_t stream = nullptr);
cudaError_t run_tiled_tp4(Arguments args, int tokens, WideRoutingPlan* plan,
                          cudaStream_t stream = nullptr);
cudaError_t run_panel_tp4(Arguments args, int tokens, WideRoutingPlan* plan,
                          cudaStream_t stream = nullptr);

// One routing pass for a longer prefill. Allocate activated/projected for
// the full token count. The regular execution path still uses 2048-row chunks.
struct PrefillRoutingPlan {
    static constexpr int capacity = 4096;
    int size;
    int counts[experts / 2];
    int routes[experts / 2][capacity];
    int tiles[experts / 2 + capacity * topk / 64];
};
cudaError_t run_prefill_tp4(Arguments args, int tokens, PrefillRoutingPlan* plan,
                            cudaStream_t stream = nullptr);

}  // namespace cloudsllm::moe
