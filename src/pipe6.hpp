#pragma once
#include "reduce4.hpp"
#include "cloudsllm/residual3.cuh"
#include <memory>
#include <new>

namespace cloudsllm {
// One owner per network. Only the in-place reduction runs on this stream.
// All post tensors, including the live residual, belong to the main stream.
class Pipe6 {
    using bf=ops::bf;
    static constexpr int tile=reduce4::tile_rows, max_tiles=residual3::wide_rows/tile;
    cudaStream_t side{};
    cudaEvent_t ready{}, done[max_tiles]{};

    Pipe6()=default;
    cudaError_t init() {
        auto rc=cudaStreamCreateWithPriority(&side,cudaStreamNonBlocking,-1);
        if(rc==cudaSuccess) rc=cudaEventCreateWithFlags(&ready,cudaEventDisableTiming);
        for(auto& e:done)
            if(rc==cudaSuccess) rc=cudaEventCreateWithFlags(&e,cudaEventDisableTiming);
        return rc;
    }

public:
    Pipe6(const Pipe6&)=delete;
    Pipe6& operator=(const Pipe6&)=delete;
    ~Pipe6() {
        for(auto e:done) if(e) cudaEventDestroy(e);
        if(ready) cudaEventDestroy(ready);
        if(side) cudaStreamDestroy(side);
    }
    // Recheck capture on every eligible forward, even on a cache hit.
    static cudaError_t acquire(std::unique_ptr<Pipe6>& cache,cudaStream_t main,Pipe6*& active) {
        active=nullptr;
        cudaStreamCaptureStatus status;
        auto rc=cudaStreamIsCapturing(main,&status);
        if(rc!=cudaSuccess || status!=cudaStreamCaptureStatusNone) return rc;
        if(!cache) {
            std::unique_ptr<Pipe6> fresh(new(std::nothrow) Pipe6);
            if(!fresh) return cudaErrorMemoryAllocation;
            rc=fresh->init();
            if(rc!=cudaSuccess) return rc;
            cache=std::move(fresh);
        }
        active=cache.get();
        return cudaSuccess;
    }

    enum class Mark { first_ready, next_ready, mixed };
    template<class Trace>
    cudaError_t run(bf* base,bf* mc,int rows,int rank,ops::Mix a,bf* updated,
                    cudaStream_t main,Trace trace) {
        if(!updated || !a.normalized || a.mixed || a.count<2 || a.count>9 ||
           (rows!=8192 && rows!=16384)) return cudaErrorInvalidValue;
        for(int k=0;k<a.count;++k) if(!a.residual[k]) return cudaErrorInvalidValue;
        const int parts=rows/tile;
        auto rc=cudaEventRecord(ready,main);
        if(rc==cudaSuccess) rc=cudaStreamWaitEvent(side,ready,0);
        for(int j=0;j<parts && rc==cudaSuccess;++j) {
            rc=reduce4::sum_tile(base,mc,rows,j*tile,rank,side);
            if(rc==cudaSuccess) rc=cudaEventRecord(done[j],side);
        }
        // Every event follows that tile's cross-rank exit gate. The last
        // wait joins the entire side stream before FFN can reuse the arena.
        try {
            for(int j=0;j<parts && rc==cudaSuccess;++j) {
                const int off=j*tile*residual3::hidden;
                auto part=a;
                for(int k=0;k<part.count;++k) part.residual[k]+=off;
                part.normalized+=off;
                if(j) trace(Mark::mixed);
                rc=cudaStreamWaitEvent(main,done[j],0);
                if(rc!=cudaSuccess) break;
                trace(j ? Mark::next_ready : Mark::first_ready);
                rc=residual3::mix(part,tile,base+off,updated+off,main);
            }
        } catch(...) {
            (void)cudaStreamSynchronize(side);
            throw;
        }
        if(rc!=cudaSuccess) (void)cudaStreamSynchronize(side);
        return rc;
    }
};
} // namespace cloudsllm
