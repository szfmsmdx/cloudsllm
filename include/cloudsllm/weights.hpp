#pragma once

#include <ATen/core/Tensor.h>
#include <memory>
#include <string>

namespace cloudsllm {

// Index produced by tools/weight_map.py after checking the pinned checkpoint.
// host() exposes read-only CPU storage. Do not modify its contents.
class Weights {
public:
    Weights(const std::string& directory, const std::string& index, int rank);
    int rank() const { return rank_; }
    at::Tensor host(const std::string& name) const;
    at::Tensor get(const std::string& name, int dim = -1, int parts = 8, int part = -1) const;
private:
    struct Index;
    std::shared_ptr<Index> index_;
    int rank_;
};

} // namespace cloudsllm
