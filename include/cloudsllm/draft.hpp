#pragma once
#include <ATen/core/Tensor.h>
#include <memory>
#include <tuple>

namespace cloudsllm {
class Weights;

// tokens [B,4] int64, candidate IDs [B,4,32] int64, conditional q [B,4,32] FP32.
using DraftProposal = std::tuple<at::Tensor, at::Tensor, at::Tensor>;
// Number of input positions to commit [B] int32 including the anchor, then
// one output token [B] int64 that becomes the next anchor.
using BlockResult = std::tuple<at::Tensor, at::Tensor>;

class Draft {
public:
    // One unsharded draft. The target embedding and head must both be
    // [163840,7168] BF16 and live on the same device as the draft weights.
    Draft(const Weights& draft, const at::Tensor& embed, const at::Tensor& head, int batch);
    ~Draft();
    // features [B,T,6,7168] BF16 from target AttnRes before input RMSNorm on
    // layers 8,24,52,68,84,92 (zero-based). counts [B] int32/int64, 0..T.
    void append(const at::Tensor& features, const at::Tensor& counts);
    // Anchor [B] int32/int64 is not in the cache. Uniforms [B,4] FP32.
    DraftProposal propose(const at::Tensor& anchor, const at::Tensor& uniforms) const;
    void select(at::Tensor slots);
    void clear(int slot);
    void copy_state(int source, int target);
    void reset();  // Invalidate all sequences.
    // Synchronous diagnostic only. Compare all FP8 ring bytes and lengths,
    // including unused positions, in two ranges of physical slots.
    bool same_state(int left, int right, int count) const;
private:
    friend class Checkpoints;
    void checkpoint(int slot,unsigned char* host,bool load);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Fixed benchmark sampling: temperature 1.0, target p truncated at top-p 0.95.
// Supply independent U[0,1) FP32 tensors for proposal, verification, and sampling.
at::Tensor sample_target(const at::Tensor& logits, const at::Tensor& uniforms); // [B,V], [B]
BlockResult verify_block(const at::Tensor& logits,        // [B,5,V]
                         const at::Tensor& tokens,        // [B,4]
                         const at::Tensor& candidate_ids, // [B,4,K]
                         const at::Tensor& q,             // [B,4,K]
                         const at::Tensor& uniforms);     // [B,5]
}  // namespace cloudsllm
