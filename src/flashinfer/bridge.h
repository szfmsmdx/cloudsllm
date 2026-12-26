#pragma once
#include <stddef.h>
#include <stdint.h>

// Research ABI. Callers own contiguous buffers on one current CUDA device.
// No allocations or copies to/from GPU are performed by this host bridge.
struct FiRun {
    void *stream, *arena;
    size_t capacity, used;
    int device, tokens, ep, precision, route, deferred, tile, tactic, enable_pdl;
    void *ids, *mix, *x, *xq, *xs, *w13, *s13, *w2, *s2, *alpha, *beta, *out;
    // Only valid in deferred mode and before the same arena is reused.
    void *partials, *permutation;
    int64_t rows;
};
extern "C" const char* fi_open(const char* moe_so, const char* cubins, const char* quant_so);
extern "C" const char* fi_run(FiRun* run);
// Return up to capacity (tile, tactic) pairs. count always reports total.
extern "C" const char* fi_configs(int tokens, int precision, int* pairs, int capacity, int* count);

inline constexpr uint64_t fi_signature = (uint64_t(0x07200002) << 32) | sizeof(FiRun);
extern "C" uint64_t fi_bridge_signature();
