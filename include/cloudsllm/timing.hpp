#pragma once
#include <atomic>
#include <cstdint>
#include <memory>

namespace at { class Tensor; }
namespace cloudsllm::timing {

// Each mark attributes the preceding interval to the named stage. All events
// are recorded on the executing CUDA stream. No per-layer synchronization.
enum class Stage {
    inputs, draft, residual, kda, index, exchange, topk, attention, gather,
    projection, reduce, router, experts, head, sample, commit, finish, count
};
class Meter {
public:
    explicit Meter(bool detailed);
    ~Meter();
    void start(int batch, int steps, int span, int64_t visible, const char* phase,
               std::atomic<uint64_t>& counter);
    void stop();
    void poll();
    struct Impl;
private:
    std::unique_ptr<Impl> impl_;
};
extern thread_local Meter::Impl* active;
void record(Meter::Impl&,Stage);
void sample_bounds(const at::Tensor& lengths);
void sample_routes(const at::Tensor& indices,int gathered_rows=0,int gathered_cols=0);
void sample_ffn_scatter();
inline void mark(Stage stage) {
    if (active) record(*active,stage);
}

} // namespace cloudsllm::timing
