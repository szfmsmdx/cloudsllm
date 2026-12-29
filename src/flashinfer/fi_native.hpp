#pragma once
#include <ATen/core/Tensor.h>
#include <memory>
#include <utility>

namespace cloudsllm { class Parallel; }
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
    int capacity(bool wide4=false) const;
    void upload(int begin, const at::Tensor& weights, const at::Tensor& scales,
                at::Tensor& dst, at::Tensor& factors) const;
    void preflight(const at::Tensor& packed, const at::Tensor& scales);
    // Returns FP32 and undefined, or two dense linear byte panels (MX and E8M0).
    std::pair<at::Tensor,at::Tensor> project4(const Parallel&, const at::Tensor& normed,
                                             const at::Tensor& down, const at::Tensor& slot) const;
    at::Tensor run(const at::Tensor& packed, const at::Tensor& scales,
                   const at::Tensor& latent, const at::Tensor& global_ids,
                   const at::Tensor& normalized, bool wide4=false,
                   const at::Tensor& routed_slot={}, const at::Tensor& mx_scales={}) const;
};

} // namespace cloudsllm::fi
