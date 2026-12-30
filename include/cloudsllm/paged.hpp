#pragma once

#include <ATen/core/Tensor.h>
#include <memory>

namespace cloudsllm {
class Parallel;
class Weights;

// One IPC window per device, shared by all DSA layers. An application
// must stop readers on all ranks before destroying the pool.
class PagedPool {
public:
    PagedPool(int page_count, int layers, std::shared_ptr<Parallel> group);
    ~PagedPool();
    void transfer(const at::Tensor& pages,int host_pages,bool restore);
    struct Impl;
    Impl& data() const { return *impl_; }
private:
    std::unique_ptr<Impl> impl_;
};

class Retriever {
public:
    Retriever(const Weights& weights, int layer, int dsa_layer);
    // Queries and outputs are TP-local. qa is computed once per rank.
    at::Tensor run(const PagedPool& pool, const at::Tensor& pages, const at::Tensor& lengths,
                   int span, const at::Tensor& x, const at::Tensor& qa,
                   const at::Tensor& kv, bool verify5=false) const;
private:
    int number_;
    at::Tensor wk_, wq_, mix_, norm_, bias_, query_, keys_, values_;
};
} // namespace cloudsllm
