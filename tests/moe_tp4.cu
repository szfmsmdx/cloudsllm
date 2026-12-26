#include "cloudsllm/moe.cuh"

using namespace cloudsllm::moe;

extern "C" std::size_t moe_scratch_bytes() { return sizeof(RoutingPlan); }
extern "C" std::size_t moe_wide_bytes() { return sizeof(WideRoutingPlan); }

// Minimal C ABI for the independent PyTorch check. No PyTorch dependency in the kernel.
extern "C" int moe_tp4(const Arguments* args, int tokens, RoutingPlan* plan, cudaStream_t stream) {
    if (tokens < 1 || tokens > max_wide_tokens) return cudaErrorInvalidValue;
    for (int t = 0; t < tokens; t += 240) {
        const int n = tokens - t < 240 ? tokens - t : 240;
        auto a = *args;
        a.input += t * hidden;
        a.expert_ids += t * topk;
        a.routing += t * topk;
        a.activated += t * topk * (intermediate / 4);
        a.projected += t * topk * hidden;
        a.output += t * hidden;
        auto status = plan ? run_grouped_tp4(a, n, plan, stream) : run_tp4(a, n, stream);
        if (status != cudaSuccess) return status;
    }
    return cudaSuccess;
}

extern "C" int moe_wide(const Arguments* args, int tokens, WideRoutingPlan* plan, cudaStream_t stream) {
    return run_wide_tp4(*args, tokens, plan, stream);
}
