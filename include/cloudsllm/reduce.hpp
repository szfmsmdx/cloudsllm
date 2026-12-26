#pragma once

#include <ATen/core/Tensor.h>
#include <cstddef>
#include <memory>

namespace cloudsllm {
class Parallel;

// Opt-in IPC path for one process per GPU on a single eight-B300 host.
// create and close are collective and must run outside graph capture. Call
// close after the last replay, before destroying the NCCL communicator.
class PeerReduce {
public:
    // Returns nullptr on all ranks when peer mappings or launch requirements
    // are unavailable. A capacity of zero disables the path on every rank.
    static std::unique_ptr<PeerReduce> create(const Parallel& group, std::size_t capacity);
    ~PeerReduce();

    // Operates in place on the current stream. False means the unchanged
    // input must be sent through NCCL by all ranks. The callers guarantee
    // matching shapes, types, order and no overlap between calls or graphs.
    bool run(at::Tensor& x) const;
    void close(const Parallel& group);

private:
    PeerReduce();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace cloudsllm
