#include "cloudsllm/distributed_draft.hpp"
#include "cloudsllm/network.hpp"

#include <ATen/ATen.h>
#include <cstdint>

namespace cloudsllm {
namespace {
using at::Tensor;
constexpr int ranks = 8;

// Equal-size collectives require up to seven padding rows. Wrap at the batch
// boundary so a rank never selects the same physical slot twice. The padding
// rows only participate in read-only work. They never advance a cache or RNG.
class Rows {
public:
    Rows(const Parallel& group, std::int64_t batch) : group_(group), batch_(batch) {
        TORCH_CHECK(batch_ >= 1 && batch_ <= 48, "Expected 1..48 active draft rows");
        count_ = (batch_ + ranks - 1) / ranks;
        offset_ = (group_.rank() * count_) % batch_;
    }

    Tensor local(const Tensor& full) const {
        TORCH_CHECK(full.dim() > 0 && full.size(0) == batch_, "Inconsistent global batch");
        if (offset_ + count_ <= batch_) return full.narrow(0, offset_, count_);
        const auto suffix = batch_ - offset_;
        return at::cat({full.narrow(0, offset_, suffix), full.narrow(0, 0, count_ - suffix)}, 0);
    }

    Tensor collect(const Tensor& part) const {
        TORCH_CHECK(part.dim() > 0 && part.size(0) == count_, "Inconsistent local draft batch");
        return group_.gather(part.contiguous()).flatten(0, 1).narrow(0, 0, batch_);
    }

private:
    const Parallel& group_;
    std::int64_t batch_, count_, offset_;
};
}  // namespace

std::pair<at::Tensor, DraftProposal> DistributedDraft::propose(
    const Tensor& slots, const Tensor& anchor, const Tensor& uniforms) const {
    Rows rows(group_, anchor.size(0));
    draft_.select(rows.local(slots));
    auto path = draft_.propose(rows.local(anchor), rows.local(uniforms));
    auto tokens = rows.collect(std::get<0>(path));
    return {std::move(tokens), std::move(path)};
}

BlockResult DistributedDraft::verify(const Tensor& logits, const DraftProposal& local,
                                     const Tensor& uniforms) const {
    Rows rows(group_, logits.size(0));
    const auto& [tokens, ids, q] = local;
    // The conditional q and the sampled path stay together on their owner.
    // A padding row may use different coins than the live row it mirrors.
    auto [keep, bonus] = verify_block(rows.local(logits), tokens, ids, q, rows.local(uniforms));
    auto result = rows.collect(at::stack({keep.to(at::kLong), bonus}, 1));
    return {result.select(1, 0).to(at::kInt).contiguous(), result.select(1, 1).contiguous()};
}

void DistributedDraft::append(const Tensor& slots, const Tensor& features,
                              const Tensor& counts) const {
    draft_.select(slots);
    draft_.append(features, counts);
}
}  // namespace cloudsllm
