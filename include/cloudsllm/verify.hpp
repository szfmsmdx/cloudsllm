#pragma once
#include <ATen/core/Tensor.h>
#include <cstdint>
#include <memory>
#include <string>

namespace cloudsllm {

class Draft;
class Parallel;
class Network;

// Owns transient verification inputs and graph variants. The caller serializes
// all slot mutations on the capture stream. Model weights and cache addresses
// must remain fixed for the lifetime of this object.
class Verify {
public:
    Verify(Network& network, Draft* draft, Parallel& group, bool distributed, int graphs,
           std::string draft_graph_rows = "0");
    ~Verify();
    std::int64_t draft_graph_replays(int rows) const;
    // [B,6] int32 with m=materialized in col 0, candidate tokens in cols
    // 1..4, and bonus in col 5. Only candidates 1..m-1 are safe to publish.
    at::Tensor run(const at::Tensor& slots, const at::Tensor& lengths, const at::Tensor& pages,
                   const at::Tensor& anchor, int span, const at::Tensor& uniforms);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace cloudsllm
