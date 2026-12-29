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
    bool running=false, detail=false;
    Trace() = default;
    Trace(const Trace&)=delete;
    ~Trace() {
        if (active==this) active=nullptr;
        for (auto& p:points) if (p.event) cudaEventDestroy(p.event);
    }
    void put(const char* name,int64_t value=0) {
        TORCH_CHECK(count<points.size(),"Matched trace event capacity exceeded");
        auto& p=points[count++];
        if (!p.event) C10_CUDA_CHECK(cudaEventCreate(&p.event));
        p.label=name;
        p.detail=value;
        C10_CUDA_CHECK(cudaEventRecord(p.event,stream));
    }
    // 0: total only, 1: seven decoder boundaries, 2: full substage trace.
    void begin(int mode) {
        TORCH_CHECK(!active && !running && mode>=0 && mode<=2);
        running=true;
        detail=mode==2;
        stream=c10::cuda::getCurrentCUDAStream().stream();
        count=0;
        if (mode) active=this;
        put("begin");
    }
    std::vector<std::tuple<std::string,int64_t,double>> end() {
        TORCH_CHECK(running && stream==c10::cuda::getCurrentCUDAStream().stream());
        put("end");
        running=false;
        active=nullptr;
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
