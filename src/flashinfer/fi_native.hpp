#pragma once
#include <ATen/core/Tensor.h>
#include <memory>

namespace cloudsllm::fi {

// Per-rank workspace shared by all routed layers. The engine owns the
// tensors carrying the final packed weights, as it does for its native path.
class Runtime {
    struct State;
    std::unique_ptr<State> state_;
    explicit Runtime(int rank);
public:
    ~Runtime();
    static std::shared_ptr<Runtime> acquire(int rank);
    bool fp32_latent() const;
    int capacity() const;
    void upload(int begin, const at::Tensor& weights, const at::Tensor& scales,
                at::Tensor& dst, at::Tensor& factors) const;
    void preflight(const at::Tensor& packed, const at::Tensor& scales);
    at::Tensor run(const at::Tensor& packed, const at::Tensor& scales,
                   const at::Tensor& latent, const at::Tensor& global_ids,
                   const at::Tensor& normalized) const;
};

} // namespace cloudsllm::fi
