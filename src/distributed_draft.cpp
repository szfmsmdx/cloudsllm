#include "cloudsllm/distributed_draft.hpp"
#include "cloudsllm/network.hpp"
#include "cloudsllm/draft_graph.hpp"

#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <array>
#include <chrono>
#include <iostream>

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

// Each supported local shape owns an independent graph pool. B can change
// between calls, so row partitioning, wraparound and NCCL stay outside the
// graph. Only the read-only draft computation is replayed.
struct DistributedDraft::Graphs {
    struct Entry {
        int visits = 0;
        int64_t replays = 0;
        cudaStream_t stream = nullptr;
        Tensor slots, anchor, uniforms;
        DraftProposal result;
        std::unique_ptr<at::cuda::CUDAGraph> graph;
    };
    DraftGraphRows plan;
    std::array<Entry, 2> entries;

    explicit Graphs(DraftGraphRows rows) : plan(rows) {}

    DraftProposal run(Draft& draft, const Tensor& slots, const Tensor& anchor,
                      const Tensor& uniforms, int rank) {
        const int n = anchor.size(0);
        auto eager = [&] {
            draft.select(slots);
            return draft.propose(anchor, uniforms);
        };
        if (!plan.accepts(n) || !slots.is_cuda() || slots.dim() != 1 || slots.numel() != n ||
            slots.scalar_type() != at::kInt || anchor.device() != slots.device() ||
            anchor.scalar_type() != at::kLong || anchor.dim() != 1 ||
            uniforms.device() != slots.device() || uniforms.scalar_type() != at::kFloat ||
            uniforms.sizes() != at::IntArrayRef({n, 4})) return eager();

        auto& entry = entries[n - 5];
        auto current = c10::cuda::getCurrentCUDAStream();
        auto stream = current.stream();
        if (!stream || current.device_index() != slots.get_device() ||
            (entry.graph && entry.stream != stream)) return eager();
        cudaStreamCaptureStatus status;
        C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
        TORCH_CHECK(status == cudaStreamCaptureStatusNone, "Nested draft capture is unsupported");
        if (entry.visits < DraftGraphRows::warmups) {
            ++entry.visits;
            return eager();
        }
        if (!entry.graph) {
            entry.stream = stream;
            entry.slots = at::empty({n}, slots.options().dtype(at::kLong));
            entry.anchor = at::empty({n}, anchor.options());
            entry.uniforms = at::empty({n, 4}, uniforms.options());
        }
        entry.slots.copy_(slots);
        entry.anchor.copy_(anchor);
        entry.uniforms.copy_(uniforms);
        // Rebind the host-side batch and slots even after another shape or an
        // append. select aliases the int64 input. Only the device indices,
        // lengths and live ring contents are looked up inside the graph.
        draft.select(entry.slots);
        if (!entry.graph) {
            auto begin = std::chrono::steady_clock::now();
            current.synchronize();
            auto graph = std::make_unique<at::cuda::CUDAGraph>();
            graph->capture_begin();
            try {
                entry.result = draft.propose(entry.anchor, entry.uniforms);
            } catch (...) {
                try { graph->capture_end(); } catch (...) {}
                throw;
            }
            graph->capture_end();
            entry.graph = std::move(graph);
            if (!rank) {
                auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now()-begin);
                std::cerr << "Captured local draft proposal rows=" << n
                          << " seconds=" << elapsed.count() << "\n";
            }
        }
        entry.graph->replay();
        ++entry.replays;
        // Never expose the persistent graph outputs. The previous path must
        // remain usable after another proposal call.
        const auto& [tokens, ids, q] = entry.result;
        return {tokens.clone(), ids.clone(), q.clone()};
    }
};

DistributedDraft::DistributedDraft(Draft& draft, const Parallel& group, std::string graph_rows)
    : draft_(draft), group_(group) {
    auto plan = DraftGraphRows::parse(graph_rows);
    TORCH_CHECK(plan.mask >= 0, "Draft graph rows must be 0, 5, 6 or 5,6");
    if (plan.mask) graphs_ = std::make_unique<Graphs>(plan);
}
DistributedDraft::~DistributedDraft() = default;

int64_t DistributedDraft::graph_replays(int rows) const {
    return graphs_ && graphs_->plan.accepts(rows) ? graphs_->entries[rows - 5].replays : 0;
}

std::pair<at::Tensor, DraftProposal> DistributedDraft::propose(
    const Tensor& slots, const Tensor& anchor, const Tensor& uniforms) const {
    Rows rows(group_, anchor.size(0));
    DraftProposal path;
    if (graphs_) {
        path = graphs_->run(draft_, rows.local(slots), rows.local(anchor), rows.local(uniforms),
                            group_.rank());
    } else {
        draft_.select(rows.local(slots));
        path = draft_.propose(rows.local(anchor), rows.local(uniforms));
    }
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
