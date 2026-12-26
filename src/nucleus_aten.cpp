#include "cloudsllm/nucleus.hpp"
#include "cloudsllm/nucleus.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

namespace cloudsllm::nucleus {

at::Tensor distribution(const at::Tensor& logits) {
    TORCH_CHECK(logits.dim() >= 1 && logits.is_cuda() && logits.is_floating_point() &&
                logits.get_device() == c10::cuda::current_device(), "Expected CUDA logits");
    auto vocab = logits.size(-1);
    TORCH_CHECK(vocab > 0 && vocab <= 163840 && logits.numel() > 0 &&
                logits.numel() <= 240 * vocab, "Invalid top-p batch or vocabulary");
    auto rows = logits.numel() / vocab;
    auto probs = logits.to(at::kFloat).softmax(-1).contiguous();
    auto cut = at::empty({rows, 1}, probs.options());
    auto bytes = cloudsllm_nucleus_workspace(rows, vocab);
    auto work = at::empty({int64_t(bytes)}, probs.options().dtype(at::kByte));
    C10_CUDA_CHECK(cloudsllm_nucleus_cutoff(probs.const_data_ptr<float>(), cut.data_ptr<float>(),
                                           rows, vocab, work.data_ptr(), bytes,
                                           c10::cuda::getCurrentCUDAStream().stream()));
    at::_assert_async((cut > 0).all(), "Invalid softmax probability mass");
    auto flat = probs.view({rows, vocab});
    flat.masked_fill_(flat < cut, 0);
    return probs.div_(probs.sum(-1, true));
}

}  // namespace cloudsllm::nucleus
