#pragma once
#include "bridge.h"
#include <cuda_runtime_api.h>

// Inputs [experts,3,H*I/divisor] in W1,W2,W3 order. All destinations
// are disjoint from the source. H=3584, I=768, divisor=2 or 32.
extern "C" int fi_pack(const void* w, const void* s, void* w13, void* s13, void* w2, void* s2,
                       int experts, cudaStream_t stream);
// Convert the deferred permutation and BF16 FC2 rows into a rank-local FP32 sum.
extern "C" int fi_reduce(const FiRun* args, float* output);
// Optional FP32 input with a possibly larger row stride (in elements).
extern "C" int fi_front(const float* x, int stride, FiRun* args);
// Explicit wide-prefill entry; the ordinary entry keeps its old shape policy.
extern "C" int fi_front4(const float* x, int stride, FiRun* args);
// Projected rank-local FP32 [T/8,3584] -> linear MX and E8M0 panels.
// The caller supplies either local pointers or this rank's multicast offsets.
extern "C" int fi_latent4(const float* x, uint8_t* q, uint8_t* s, int rows, int multicast,
                          cudaStream_t stream);
extern "C" uint64_t fi_adapt_signature();
// Convert normalized, globally indexed top-k rows from the C++ router.
extern "C" int fi_routes(const int64_t* ids, const float* mix, FiRun* args);
