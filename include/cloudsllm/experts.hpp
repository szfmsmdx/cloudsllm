#pragma once

#include <ATen/core/Tensor.h>

namespace cloudsllm {

class Weights;

// One Kimi K3.1 Pro routed-expert layer, EP2 x TP4. Caller owns the latent
// projection, normalization, shared experts, cross-rank reduction and up projection.
struct Experts {
    Experts(const Weights& w, int layer);

    // BF16 [T,7168] and [T,3584] on this rank -> local FP32 [T,3584].
    at::Tensor forward(const at::Tensor& normed, const at::Tensor& latent) const;

private:
    enum class Layout { original, tiled, panel, prefill };
    Layout layout_=Layout::original;
    int first_;
    int profile_layer_ = 0;
    at::Tensor gate_, bias_, packed_, scales_;
};

}  // namespace cloudsllm
