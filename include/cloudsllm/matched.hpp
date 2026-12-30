#pragma once

// Diagnostic-only: all markers are ordered on the current model stream.
// No sync, tensor copies, cross-rank operations, or host timers inside a pass.
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <array>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

namespace cloudsllm::matched {
cudaError_t clock_write(unsigned long long*,cudaStream_t);
struct Trace;
inline thread_local Trace* active = nullptr;
struct Trace {
    struct Point {
        cudaEvent_t event{};
        const char* label{};
        int64_t detail{};
    };
    std::array<Point,4096> points{};
    size_t count=0;
    cudaStream_t stream{};
    bool running=false, detail=false, in_graph=false;
    unsigned long long *ticks=nullptr, prior=0;
    Trace() = default;
    Trace(const Trace&)=delete;
    ~Trace() {
        if(ticks) cudaFree(ticks);
        if (active==this) active=nullptr;
        for (auto& p:points) if (p.event) cudaEventDestroy(p.event);
    }
    void put(const char* name,int64_t value=0) {
        TORCH_CHECK(count<points.size(),"Matched trace event capacity exceeded");
        auto& p=points[count++];
        if (!in_graph && !p.event) C10_CUDA_CHECK(cudaEventCreate(&p.event));
        p.label=name;
        p.detail=value;
        if(in_graph) C10_CUDA_CHECK(clock_write(ticks+count-1,stream));
        else C10_CUDA_CHECK(cudaEventRecord(p.event,stream));
    }
    // 0: total only, 1: seven decoder boundaries, 2: full substage trace.
    // 3: Verify graph capture. Call replay_times() instead of end() and
    // keep this trace alive until the captured graph has been destroyed.
    void begin(int mode) {
        TORCH_CHECK(!active && !running && mode>=0 && mode<=3);
        running=true;
        detail=mode==2;
        stream=c10::cuda::getCurrentCUDAStream().stream();
        count=0;
        if (mode) active=this;
        in_graph=mode==3;
        if(in_graph && !ticks)
            C10_CUDA_CHECK(cudaMalloc((void**)&ticks,points.size()*sizeof(*ticks)));
        if(!in_graph) put("begin");
    }
    std::vector<std::tuple<std::string,int64_t,double>> end() {
        TORCH_CHECK(running && stream==c10::cuda::getCurrentCUDAStream().stream());
        put("end");
        running=false;
        active=nullptr;
        return replay_times();
    }
    std::vector<std::tuple<std::string,int64_t,double>> replay_times() {
        if(in_graph){
            TORCH_CHECK(count==653 && stream==c10::cuda::getCurrentCUDAStream().stream());
            active=nullptr;
            running=false;
            std::array<unsigned long long,4096> stamps;
            C10_CUDA_CHECK(cudaMemcpyAsync(stamps.data(),ticks,count*sizeof(*ticks),
                                           cudaMemcpyDeviceToHost,stream));
            C10_CUDA_CHECK(cudaStreamSynchronize(stream));
            TORCH_CHECK(stamps[0]>prior,"stale timestamp");
            std::vector<std::tuple<std::string,int64_t,double>> out;
            out.reserve(count);
            for(size_t i=0;i<count;i++){
                TORCH_CHECK(!i || stamps[i]>=stamps[i-1],"out of order");
                out.emplace_back(points[i].label,points[i].detail,double(stamps[i]-stamps[0])*1.e-6);
            }
            prior=stamps[count-1];
            return out;
        }
        TORCH_CHECK(count>1);
        C10_CUDA_CHECK(cudaEventSynchronize(points[count-1].event));
        std::vector<std::tuple<std::string,int64_t,double>> result;
        result.reserve(count);
        for (size_t i=0;i<count;++i) {
            float ms=0;
            if (i) C10_CUDA_CHECK(cudaEventElapsedTime(&ms,points[0].event,points[i].event));
            result.emplace_back(points[i].label,points[i].detail,ms);
        }
        return result;
    }
};
inline void mark(const char* name,int64_t value=0) {
    if (active && active->detail) active->put(name,value);
}
inline void boundary(const char* name,int64_t value=0) {
    if (active) active->put(name,value);
}
} // namespace cloudsllm::matched
