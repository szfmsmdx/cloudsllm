#pragma once

#include <ATen/core/Tensor.h>
#ifdef CLOUDSLLM_USE_FLASHINFER
#include "cloudsllm/front6.hpp"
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
    at::Tensor forward_fp32(const Parallel& group, const at::Tensor& normed,
                            const at::Tensor& projection, bool wide4=false,
                            const at::Tensor& routed_slot={}, front6::Lane lane={},
                            bool verify5=false) const;
#endif
    // Local FP32 [T,3584], except that a wide K31 FI call may finalize
    // directly to the caller's BF16 [T,3584] NVLS slot and return its view.
    at::Tensor forward(const Parallel& group, const at::Tensor& normed, const at::Tensor& latent,
                       bool wide4=false, const at::Tensor& routed_slot={},
                       const at::Tensor& mx_scales={}, bool verify5=false) const;

private:
    enum class Layout { original, tiled, panel, prefill };
    Layout layout_=Layout::original;
    int first_;
    int profile_layer_ = 0;
#ifdef CLOUDSLLM_USE_FLASHINFER
    std::shared_ptr<fi::Runtime> fi_;
    at::Tensor forward6(const Parallel&,const at::Tensor& normed,const at::Tensor& projection,
                        const at::Tensor& routed_slot,front6::Lane lane) const;
#endif
    at::Tensor gate_, bias_, packed_, scales_;
};

}  // namespace cloudsllm
