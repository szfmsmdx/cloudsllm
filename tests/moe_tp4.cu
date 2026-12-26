#include "cloudsllm/moe.cuh"

using namespace cloudsllm::moe;

extern "C" std::size_t moe_scratch_bytes() { return sizeof(RoutingPlan); }
extern "C" std::size_t moe_wide_bytes() { return sizeof(WideRoutingPlan); }
extern "C" std::size_t moe_prefill_bytes() { return sizeof(PrefillRoutingPlan); }

// Match the runtime's 2048-token split when comparing against a single
// 4096-token pass. Keep the intermediates for every chunk for bitwise checks.
template<int Limit, class Run>
int chunks(const Arguments* args, int tokens, Run run) {
    if (tokens < 1 || tokens > PrefillRoutingPlan::capacity) return cudaErrorInvalidValue;
    for (int t = 0; t < tokens; t += Limit) {
        const int n = tokens - t < Limit ? tokens - t : Limit;
        auto a = *args;
        a.input += t * hidden;
        a.expert_ids += t * topk;
        a.routing += t * topk;
        a.activated += t * topk * (intermediate / 4);
        a.projected += t * topk * hidden;
        a.output += t * hidden;
        auto status = run(a, n);
        if (status != cudaSuccess) return status;
    }
    return cudaSuccess;
}

extern "C" int moe_tp4(const Arguments* args, int tokens, RoutingPlan* plan, cudaStream_t stream) {
    return chunks<240>(args, tokens, [&](Arguments a, int n) {
        return plan ? run_grouped_tp4(a, n, plan, stream) : run_tp4(a, n, stream);
    });
}

extern "C" int moe_wide(const Arguments* args, int tokens, WideRoutingPlan* plan, cudaStream_t stream) {
    return chunks<max_wide_tokens>(args, tokens, [&](Arguments a, int n) {
        return run_wide_tp4(a, n, plan, stream);
    });
}

extern "C" int moe_prepare(const Arguments* input, std::uint8_t* dst, std::uint8_t* dst_scales,
                           cudaStream_t stream) {
    return prepare_tp4(input->packed, input->scales, dst, dst_scales, experts / 2, stream);
}

extern "C" int moe_tiled(const Arguments* args, int tokens, WideRoutingPlan* plan, cudaStream_t stream) {
    return chunks<max_wide_tokens>(args, tokens, [&](Arguments a, int n) {
        return run_tiled_tp4(a, n, plan, stream);
    });
}

extern "C" int moe_panel(const Arguments* args, int tokens, WideRoutingPlan* plan, cudaStream_t stream) {
    return chunks<max_wide_tokens>(args, tokens, [&](Arguments a, int n) {
        return run_panel_tp4(a, n, plan, stream);
    });
}

extern "C" int moe_prefill(const Arguments* args, int tokens, PrefillRoutingPlan* plan, cudaStream_t stream) {
    return run_prefill_tp4(*args, tokens, plan, stream);
}
