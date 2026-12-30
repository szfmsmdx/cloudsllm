#pragma once
#include "cloudsllm/ops.cuh"

namespace cloudsllm::residual3 {
using ops::bf;
// Non-overlapping input, broadcast output and 2 MiB of signal storage.
// Capacity is fixed for the lifetime of all three regions, not per call.
inline constexpr int latent=3584, hidden=7168;
inline constexpr int narrow_rows=4096, wide_rows=16384;
constexpr int buffer_elems(int capacity) { return capacity*(latent+2*hidden)+(2<<19); }
static_assert(buffer_elems(narrow_rows)==142<<19 && buffer_elems(wide_rows)==562<<19);
struct Arena {
    bf* local;
    bf* multicast;
    int capacity=narrow_rows;
    int output_offset() const { return capacity*(latent+hidden); }
    int signal_offset() const { return capacity*(latent+2*hidden); }
    bool supports(int m) const {
        return m<=capacity && (m==2048 || m==4096 || m==8192 || m==16384);
    }
};

cudaError_t fence(Arena a,cudaStream_t stream);
cudaError_t norm(Arena a,const bf* gamma,bf* dst,int rows,int rank,cudaStream_t stream);
cudaError_t finish(Arena a,const bf* shard,const bf* prefix,int rows,int rank,cudaStream_t stream);

// With add!=nullptr the new last input is BF16(previous + add); store
// it to updated while mixing (distinct storage, reused by the FFN).
cudaError_t mix(ops::Mix inputs,int rows,const bf* add,bf* updated,cudaStream_t stream);

// Decode-only AttnRes (2..9 inputs, 150..240 rows in multiples of five).
// Receives an already updated prefix. Same FP32 query, BF16 pre-norm
// rounding and optional tap semantics as ops::mix_norm.
cudaError_t post7(ops::Mix inputs,int rows,cudaStream_t stream);
}  // namespace cloudsllm::residual3
