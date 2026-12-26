#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace cloudsllm::kda {

// All device tensors are contiguous. B batch elements, T steps, H local
// heads, D = 128. f and b are raw logits, before the bounded gate / sigmoid.
struct Arguments {
    const __nv_bfloat16 *q, *k, *v, *f, *g;   // [B,T,H,D]
    const __nv_bfloat16* b;                  // [B,T,H]
    const float* conv;                       // [3,H,D,4] Q,K,V order
    const float* a_log;                      // [H] local slice, not [128]
    const float* dt_bias;                    // [H,D]
    const float* norm;                       // [D]
    float* state;                            // [B,H,D,D] value-major
    __nv_bfloat16* history;                  // [B,3,3,H,D] QKV then oldest first
    __nv_bfloat16* output;                   // [B,T,H,D] before o_proj
    float* journal;                          // null or [B,T,H,3,D] decay,key,update
    int batch, steps, heads;
    // Optional device [B] map into state/history only. Caller guarantees
    // distinct, valid physical slots, unchanged until a pending commit.
    const int* slots = nullptr;
};

// Null journal commits all steps. Non-null journal verifies up to 5 steps
// without modifying either persistent buffer. Preserve q/k/v and the journal
// until commit, on the same stream, without interleaving another update.
extern "C" cudaError_t cloudsllm_kda_forward(Arguments args, cudaStream_t stream);

// keep: device int32 [B], number of materialized input slots, not the
// number of drafted tokens. Invalid lengths set *invalid to 1 and do not
// change that row. The caller initializes the device error flag to zero.
extern "C" cudaError_t cloudsllm_kda_commit(Arguments args, const int* keep,
                                           int* invalid, cudaStream_t stream);

// Optional TP8, B=48 T=5 specializations. Same planar layout and journal,
// so either function can be paired with the original implementation.
// replay4 also requires 16-byte aligned state and journal.
extern "C" cudaError_t cloudsllm_kda_verify5(Arguments args, cudaStream_t stream);
extern "C" cudaError_t cloudsllm_kda_replay4(Arguments args, const int* keep,
                                             int* invalid, cudaStream_t stream);

}  // namespace cloudsllm::kda
