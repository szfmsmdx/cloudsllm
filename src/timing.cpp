#include "cloudsllm/timing.hpp"
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <array>
#include <ATen/ATen.h>
#include <bitset>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <sstream>
#include <vector>

namespace cloudsllm::timing {
thread_local Meter::Impl* active=nullptr;
namespace {
using Counter=std::atomic<uint64_t>;
constexpr std::array names{"inputs","draft","residual","kda","index","exchange","topk",
    "attention","gather","projection","reduce","router","experts","head","sample","commit","finish"};
static_assert(names.size()==size_t(Stage::count));
struct Point {
    cudaEvent_t stamp;
    Stage stage;
};
struct Trace {
    std::vector<Point> events;
    std::vector<at::Tensor> routes;
    int gate_gather_rows=0,ffn_rs_layers=0;
    at::Tensor lengths;
    std::pair<int,int> volume() {
        // Deferred snapshot outside the timed interval. Keep one handle to
        // the pre-existing top-k IDs per layer, and never export raw IDs.
        TORCH_CHECK(routes.size()==92);
        auto all=at::stack(routes).cpu().contiguous();
        routes.clear();
        auto* ids=all.const_data_ptr<int64_t>();
        int assignments=0,experts=0;
        for (int l=0;l<92;++l) {
            std::bitset<448> seen[2];
            int count[2]={};
            for (int i=0;i<batch*steps*16;++i) {
                int id=*ids++;
                TORCH_CHECK(id>=0 && id<896);
                ++count[id/448];
                seen[id/448].set(id%448);
            }
            assignments+=std::max(count[0],count[1]);
            experts+=std::max(seen[0].count(),seen[1].count());
        }
        if (batch==1 && (steps==8192 || steps==16384)) {
            auto* trace=std::getenv("CLOUDSLLM_MOE_TRACE7");
            if (trace && !std::strcmp(trace,"1")) report_tiles(all.const_data_ptr<int64_t>());
        }
        return {experts,assignments};
    }
    size_t count=0;
    Counter* counter=nullptr;
    const char* phase=nullptr;
    int batch,steps,span;
    int64_t visible;

    ~Trace() { for (auto& p : events) cudaEventDestroy(p.stamp); }
    void push(Stage stage) {
        if (count==events.size()) {
            events.push_back({});
            C10_CUDA_CHECK(cudaEventCreate(&events.back().stamp));
        }
        auto& e=events[count++];
        e.stage=stage;
        C10_CUDA_CHECK(cudaEventRecord(e.stamp,c10::cuda::getCurrentCUDAStream().stream()));
    }
    bool ready() const {
        auto rc=cudaEventQuery(events[count-1].stamp);
        if (rc==cudaErrorNotReady) return false;
        C10_CUDA_CHECK(rc);
        return true;
    }
    float ms(size_t first,size_t last) const {
        float result{};
        C10_CUDA_CHECK(cudaEventElapsedTime(&result,events[first].stamp,events[last].stamp));
        return result;
    }
    // Wide diagnostic only. Reuse the validated CPU copy and recorded
    // events; do not synchronize a live layer or export per-token IDs.
    void report_tiles(const int64_t* ids) const {
        int layer=0;
        for (size_t i=1;i<count;++i) {
            if (events[i].stage!=Stage::experts) continue;
            ++layer;
            TORCH_CHECK(layer<=92,"Unexpected MoE timing event");
            std::array<int,896> freq{};
            for (int j=0;j<steps*16;++j) ++freq[*ids++];
            std::ostringstream line;
            line<<"moe7_layer {\"steps\":"<<steps<<",\"span\":"<<span
                <<",\"layer\":"<<layer<<",\"expert_us\":"<<1000.*ms(i-1,i)<<",\"ep\":[";
            // Also count an even/odd split as an offline control. The
            // actual tensors and the contiguous EP ownership never change.
            int even=0,even256=0;
            for (int ep=0;ep<2;++ep) {
                int rows=0,active=0,peak=0,t64=0,t128=0,t192=0,t256=0;
                for (int j=0;j<448;++j) {
                    int n=freq[ep*448+j];
                    rows+=n;
                    active+=n>0;
                    peak=std::max(peak,n);
                    t64+=(n+63)/64;
                    t128+=(n+127)/128;
                    t192+=(n+191)/192;
                    t256+=(n+255)/256;
                    if (!(j&1)) {
                        even+=n;
                        even256+=(n+255)/256;
                    }
                }
                line<<(ep?",":"")<<"{\"routes\":"<<rows<<",\"active\":"<<active
                    <<",\"peak\":"<<peak<<",\"tiles64\":"<<t64<<",\"tiles128\":"<<t128
                    <<",\"tiles192\":"<<t192<<",\"tiles256\":"<<t256<<"}";
            }
            line<<"],\"even_routes\":"<<even<<",\"even_tiles256\":"<<even256<<"}\n";
            std::clog<<line.str();
        }
        TORCH_CHECK(layer==92,"Missing MoE timing events");
    }
    void publish(bool detailed) {
        auto total=ms(0,count-1);
        counter->fetch_add(uint64_t(total*1000.+0.5),std::memory_order_relaxed);
        if (!detailed) return;
        std::array<double,names.size()> sums{};
        for (size_t i=1;i<count;++i)
            sums[size_t(events[i].stage)]+=ms(i-1,i);
        std::ostringstream line;
        line<<"gpu_pass {\"phase\":\""<<phase<<"\",\"batch\":"<<batch
            <<",\"steps\":"<<steps<<",\"span\":"<<span<<",\"visible\":"<<visible
            <<",\"total_ms\":"<<total;
        if (lengths.defined()) {
            auto lens=lengths.cpu();
            auto* start=lens.const_data_ptr<int>();
            int64_t positions=0;
            for (int j=0;j<batch;++j)
                for (int i=1;i<=steps;++i)
                    positions+=std::max(2048,((start[j]+i+63)/64)*64);
            positions+=((8-(steps*batch)%8)%8)*2048;
            line<<",\"pushed_positions\":"<<positions;
            lengths=at::Tensor();
        }
        if (!routes.empty()) {
            auto [experts,assignments]=volume();
            line<<",\"critical_experts\":"<<experts<<",\"critical_routes\":"<<assignments;
            line<<",\"gate_gather_rows\":"<<gate_gather_rows
                <<",\"ffn_rs_layers\":"<<ffn_rs_layers;
        }
        line<<",\"stage_ms\":{";
        for (size_t i=0;i<names.size();++i)
            line<<(i?",\"":"\"")<<names[i]<<"\":"<<sums[i];
        line<<"}}\n";
        std::clog<<line.str();
    }
};
} // namespace

struct Meter::Impl {
    bool detailed;
    std::deque<std::unique_ptr<Trace>> pending;
    std::vector<std::unique_ptr<Trace>> free;
};
Meter::Meter(bool detailed) : impl_(std::make_unique<Impl>()) { impl_->detailed=detailed; }
Meter::~Meter() { if (active==impl_.get()) active=nullptr; }
void sample_bounds(const at::Tensor& lengths) {
    if (active) active->pending.back()->lengths=lengths.clone();
}
void sample_routes(const at::Tensor& indices,int gathered_rows) {
    if (!active) return;
    auto& trace=*active->pending.back();
    TORCH_CHECK(trace.routes.empty() || trace.gate_gather_rows==gathered_rows);
    trace.gate_gather_rows=gathered_rows;
    trace.routes.push_back(indices);
}
void sample_ffn_scatter() {
    if (active) ++active->pending.back()->ffn_rs_layers;
}
void record(Meter::Impl& m,Stage stage) { m.pending.back()->push(stage); }
void Meter::start(int batch,int steps,int span,int64_t visible,const char* phase,Counter& counter) {
    auto& m=*impl_;
    if (m.free.empty()) m.free.emplace_back(std::make_unique<Trace>());
    m.pending.emplace_back(std::move(m.free.back()));
    m.free.pop_back();
    auto& trace=*m.pending.back();
    trace.batch=batch;
    trace.steps=steps;
    trace.span=span;
    trace.visible=visible;
    trace.phase=phase;
    trace.counter=&counter;
    trace.count=0;
    trace.gate_gather_rows=0;
    trace.ffn_rs_layers=0;
    trace.push(Stage::inputs);
    if (m.detailed) active=&m;
}
void Meter::stop() {
    active=nullptr;
    record(*impl_,Stage::finish);
}
void Meter::poll() {
    auto& m=*impl_;
    while (!m.pending.empty() && m.pending.front()->ready()) {
        auto& trace=m.pending.front();
        trace->publish(m.detailed);
        m.free.emplace_back(std::move(trace));
        m.pending.pop_front();
    }
}
} // namespace cloudsllm::timing
