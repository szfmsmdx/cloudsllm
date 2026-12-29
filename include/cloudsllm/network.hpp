#pragma once

#include <ATen/core/Tensor.h>
#include <memory>
#include <string>
#include <utility>

namespace cloudsllm {

class Weights;
std::string unique_id();

class Parallel {
public:
    Parallel(const std::string& id, int rank);
    ~Parallel();
    int rank() const;
    void reduce(at::Tensor& x) const;
    void broadcast(at::Tensor x) const;
    at::Tensor exchange(const at::Tensor& x) const;
    at::Tensor gather(const at::Tensor& x) const;
    // A shared 84 or 336 MiB staging area used sequentially by DSA and FFN.
    // Callers issuing remote writes fence before first write, after publication,
    // and after consuming results. The FFN output has its own 56 or 224 MiB.
    void attach_tail3(at::Tensor buffer, std::uint64_t multicast);
    void* stage3() const;
    void* multicast3() const;
    void fence3() const;
    const at::Tensor& storage3() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// The probe path uses one stream per rank, with persistent per-request state.
// All ranks call the same operations in the same order.
class Network {
public:
    Network(const Weights& weights, std::shared_ptr<Parallel> group, int layers);
    ~Network();
    void chunked(bool enable);
    void reset(int batch, int capacity);
    void enable_paged(const Weights& w, int page_count, int state_count);
    void select(at::Tensor slots, at::Tensor pages, at::Tensor lengths);
    void clear(int slot);
    void transfer(const at::Tensor& pages,int host_pages,bool restore);
    void copy_state(int source, int target);
    // Returns [B,logit_rows,vocab] logits and optionally [B,T,6,H] DFlash2 features.
    std::pair<at::Tensor,at::Tensor> forward(at::Tensor ids, int span, bool verify,
                                             bool features, bool last_only);
    void commit(at::Tensor keep);
    at::Tensor lengths() const;
    at::Tensor error() const;
    at::Tensor embed() const;
    at::Tensor head() const;
private:
    friend class Checkpoints;
    void checkpoint(int slot,unsigned char* host,bool load);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cloudsllm
