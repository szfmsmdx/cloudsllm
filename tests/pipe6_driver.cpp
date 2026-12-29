// Test-only adapter. Link the production reduce4.o and mix3.o.
#include "pipe6.hpp"

using namespace cloudsllm;
using ops::bf;
using Owner=std::unique_ptr<Pipe6>;

extern "C" int pipe_create(Owner** slot) {
    *slot=new(std::nothrow) Owner;
    return *slot ? cudaSuccess : cudaErrorMemoryAllocation;
}
extern "C" int pipe_free(Owner* owner) { delete owner; return 0; }

extern "C" int pipe_trial(Owner* owner,bf* base,bf* mc,int rows,int rank,int enable,
                          int count,const bf** inputs,const float* query,const bf* gamma,
                          bf* post,bf* updated,cudaStream_t s,int* selected) {
    ops::Mix a{};
    if(count<2 || count>9) return cudaErrorInvalidValue;
    for(int k=0;k<count;++k) a.residual[k]=inputs[k];
    a.count=count;
    a.query=query;
    a.gamma=gamma;
    a.normalized=post;
    Pipe6* active=nullptr;
    if(enable) {
        auto rc=Pipe6::acquire(*owner,s,active);
        if(rc!=cudaSuccess) return rc;
    }
    *selected=active!=nullptr;
    if(!active) {
        auto rc=reduce4::sum(base,mc,rows,rank,7,nullptr,nullptr,s);
        if(rc!=cudaSuccess) return rc;
        return residual3::mix(a,rows,base,updated,s);
    }
    int first=0,mixed=0,next=0;
    auto trace=[&](Pipe6::Mark mark) {
        first+=mark==Pipe6::Mark::first_ready;
        mixed+=mark==Pipe6::Mark::mixed;
        next+=mark==Pipe6::Mark::next_ready;
    };
    auto rc=active->run(base,mc,rows,rank,a,updated,s,trace);
    if(rc!=cudaSuccess) return rc;
    if(first!=1 || mixed!=rows/4096-1 || next!=mixed) return cudaErrorInvalidValue;
    return cudaSuccess;
}
