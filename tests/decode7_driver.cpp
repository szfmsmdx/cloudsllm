// Test-only adapter for the production decode, arena fence and wide reduction.
#include "decode7.hpp"
#include "reduce4.hpp"

using namespace cloudsllm;
using ops::bf;

extern "C" int decode7_available(int rank) { return decode7::available(rank); }

extern "C" int decode7_trial(bf* local,bf* multi,int capacity,int rank,int batch,
                              int layer,cudaStream_t stream) {
    auto plan=decode7::select(batch,5,true,true,true);
    if(!plan.direct(layer)) return -1;
    return decode7::pull({local,multi,capacity},plan,rank,stream);
}

// Use the original unfused kernel at the identical row count even when the
// production selector would prefer NCCL below B37. Test oracle only.
extern "C" int decode7_reference(bf* local,bf* multi,int capacity,int rank,int rows,
                                 cudaStream_t stream) {
    decode7::Plan plan{rows,true,true};
    return decode7::pull({local,multi,capacity},plan,rank,stream);
}

extern "C" int gate7_trial(bf* local,bf* multi,int capacity,int rank,int batch,
                           int layer,const bf* prior,int audit,cudaStream_t stream) {
    auto plan=decode7::select(batch,5,true,true,true,true);
    if(!plan.direct(layer)) return -1;
    return decode7::pull({local,multi,capacity},plan,rank,stream,layer,prior,audit);
}

// Test only. Exercise the excluded B=30..36 geometry to diagnose NVLS vs
// NCCL rounding. Network::forward must always use the production selector.
extern "C" int gate7_diagnostic(bf* local,bf* multi,int capacity,int rank,int batch,
                                int layer,const bf* prior,int audit,cudaStream_t stream) {
    if(batch<30 || batch>36) return -1;
    decode7::Plan plan{batch*5,true,true,true};
    if(!plan.direct(layer)) return -1;
    return decode7::pull({local,multi,capacity},plan,rank,stream,layer,prior,audit);
}

extern "C" int decode7_fence(bf* local,bf* multi,int capacity,cudaStream_t stream) {
    return residual3::fence({local,multi,capacity},stream);
}

extern "C" int decode7_wide(bf* local,bf* multi,int rank,cudaStream_t stream) {
    return reduce4::sum(local,multi,8192,rank,7,nullptr,nullptr,stream);
}
