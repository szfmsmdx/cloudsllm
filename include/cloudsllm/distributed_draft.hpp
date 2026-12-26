#pragma once

#include "cloudsllm/draft.hpp"

#include <utility>

namespace cloudsllm {
class Parallel;

// Eight replicas of the five-layer draft. Every rank keeps a complete ring
// cache so the scheduler may reorder rows and resize the active batch between
// calls. Only the proposals and verification work are partitioned by row.
// All ranks call the same operations in order on the current stream.
class DistributedDraft {
public:
    DistributedDraft(Draft& draft, const Parallel& group) : draft_(draft), group_(group) {}

    // Full-batch inputs: slot IDs [B], anchor IDs [B], FP32 uniforms [B,4].
    // Returns [B,4] proposal IDs for target inference, and the rank-local
    // path including its actual conditional probabilities for verify().
    std::pair<at::Tensor, DraftProposal> propose(const at::Tensor& slots,
                                               const at::Tensor& anchor,
                                               const at::Tensor& uniforms) const;

    // Full target logits [B,5,V], the matching local path, and independent
    // FP32 uniforms [B,5]. Returns complete [B] keep counts and bonus IDs.
    BlockResult verify(const at::Tensor& logits, const DraftProposal& local,
                       const at::Tensor& uniforms) const;

    // Full-batch append, after committing verified inputs and during prefill.
    // Clear, reset and copy slots through the underlying Draft on every rank.
    void append(const at::Tensor& slots, const at::Tensor& features, const at::Tensor& counts) const;

private:
    Draft& draft_;
    const Parallel& group_;
};

}  // namespace cloudsllm
