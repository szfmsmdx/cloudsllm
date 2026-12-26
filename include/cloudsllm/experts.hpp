#pragma once

#include <ATen/core/Tensor.h>
#ifdef CLOUDSLLM_USE_FLASHINFER
#include <memory>
#endif

namespace cloudsllm {

class Weights;
class Parallel;
#ifdef CLOUDSLLM_USE_FLASHINFER
namespace fi { class Runtime; }
#endif

// One Kimi K3.1 Pro routed-expert layer, EP2 x TP4. Caller owns the latent
// projection, normalization, shared experts, cross-rank reduction and up projection.
struct Experts {
    Experts(const Weights& w, int layer);

#ifdef CLOUDSLLM_USE_FLASHINFER
    // The optional FI front mode consumes a float projection before MXFP8.
    bool fp32_latent() const;
#endif
    // BF16 [T,7168] and [T,3584] on this rank -> local FP32 [T,3584].
    at::Tensor forward(const Parallel& group, const at::Tensor& normed,
                       const at::Tensor& latent, bool verify_five = false) const;

private:
    enum class Layout { original, tiled, panel, prefill };
    Layout layout_=Layout::original;
    int first_;
    int profile_layer_ = 0;
#ifdef CLOUDSLLM_USE_FLASHINFER
    std::shared_ptr<fi::Runtime> fi_;
#endif
    at::Tensor gate_, bias_, packed_, scales_;
};

}  // namespace cloudsllm
