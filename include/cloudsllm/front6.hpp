#pragma once
#include <cstdint>
#ifdef CLOUDSLLM_USE_FLASHINFER
#include <cuda_runtime_api.h>
#endif

namespace cloudsllm::front6 {
// Byte offsets from the start of TAIL3. The routed BF16 output occupies
// [0, q()). The rest of the panel temporarily borrows the shared BF16 slot.
struct Panel {
    static constexpr int ranks=8, hidden=3584, topk=16, blocks=32, threads=192;
    int tokens;
    constexpr int rows() const { return tokens/ranks; }
    constexpr int q(int r=0) const { return 2*tokens*hidden + r*rows()*hidden; }
    constexpr int scales(int r=0) const { return q(ranks)+r*rows()*(hidden/32); }
    constexpr int ids(int r=0) const { return scales(ranks)+r*rows()*topk*8; }
    constexpr int weights(int r=0) const { return ids(ranks)+r*rows()*topk*4; }
    constexpr int end() const { return weights(ranks); }
    constexpr bool supported(int capacity) const {
        return (tokens==8192 || tokens==16384) && tokens<=capacity;
    }
};

#ifdef CLOUDSLLM_USE_FLASHINFER
// Borrow SHARED5's lane only when shared projection is still pending.
// No handles are created here. All producer work joins before FI.
struct Lane {
    cudaStream_t side{};
    cudaEvent_t ready{}, done{};
};
cudaError_t publish_mx(const float* x,std::uint8_t* mc,Panel p,int rank,cudaStream_t side);
cudaError_t publish_routes(const std::int64_t* ids,const float* weights,std::uint8_t* mc,
                           Panel p,int rank,cudaStream_t main);
#endif
} // namespace cloudsllm::front6
