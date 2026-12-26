#pragma once

#include <ATen/core/Tensor.h>

namespace cloudsllm::nucleus {

// CUDA only. Returns normalized FP32 probabilities with all ties at the
// top-p=0.95 boundary retained. Last dimension is the vocabulary.
at::Tensor distribution(const at::Tensor& logits);

}  // namespace cloudsllm::nucleus
