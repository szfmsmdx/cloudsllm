#include "reduce4.hpp"
#include <cstdint>

namespace cloudsllm::reduce4 {
namespace {
using V = uint4;
using U = unsigned;
using B2 = __nv_bfloat162;
constexpr int width=7168, threads=512, unroll=8;
// Private 4 KiB for 14 CTA signals and 14 unicast sequence counters.
// Existing residual3 gates are at the beginning of the 2 MiB signal area.
constexpr int flag_bytes=(560<<20)+(64<<10);
constexpr int max_blocks=14;
static_assert((max_blocks*32+max_blocks)*sizeof(U)<=4096);

struct Gate {
    U* local;
    U* multi;
};

__device__ __forceinline__ void rendezvous(Gate g) {
    // Each CTA id has one corresponding CTA on all eight ranks. A CTA
    // never reads or publishes another CTA's elements. A stream cannot
    // reuse this buffer until ALL local exit barriers have completed.
    asm volatile("fence.proxy.alias;":::"memory");
    __syncthreads();
    if (!threadIdx.x) {
        U* epoch=g.local+max_blocks*32+blockIdx.x;
        U next=*epoch+8u;
        *epoch=next;
        int i=blockIdx.x*32;
        asm volatile("multimem.red.release.sys.global.add.u32 [%0],1;"::"l"(g.multi+i):"memory");
        // Signal via multicast, poll the same counter via its unicast alias.
        asm volatile("fence.proxy.alias;":::"memory");
        U got, tries=0;
        auto start=clock64();
        do {
            asm volatile("ld.acquire.sys.global.u32 %0,[%1];":"=r"(got):"l"(g.local+i):"memory");
            if (!(++tries&255u) && clock64()-start>4000000000ull)
                asm volatile("trap;");
        } while (int(got-next)<0);
    }
    __syncthreads();
    asm volatile("fence.proxy.alias;":::"memory");
}

__device__ __forceinline__ V reduce(const V* p) {
    V v;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
        :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p):"memory");
    return v;
}
__device__ __forceinline__ void publish(V* p, V v) {
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0],{%1,%2,%3,%4};"
        ::"l"(p),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory");
}
__device__ __forceinline__ U add2(U a, U b) {
    B2 v=__hadd2(*reinterpret_cast<B2*>(&a),*reinterpret_cast<B2*>(&b));
    return *reinterpret_cast<U*>(&v);
}
__device__ __forceinline__ V add(V p,V x) {
    return make_uint4(add2(p.x,x.x),add2(p.y,x.y),add2(p.z,x.z),add2(p.w,x.w));
}

template<bool Add, bool Save>
__global__ void pull(Gate gate, V* mc, const V* prefix, V* saved, int n) {
    rendezvous(gate);
    const int step=blockDim.x*gridDim.x;
    for (int pos=blockIdx.x*blockDim.x+threadIdx.x; pos<n; pos+=step*unroll) {
        V sum[unroll], prior[unroll];
        #pragma unroll
        for (int k=0;k<unroll;++k) sum[k]=reduce(mc+pos+k*step);
        if constexpr (Add) {
            #pragma unroll
            for (int k=0;k<unroll;++k) prior[k]=prefix[pos+k*step];
        }
        #pragma unroll
        for (int k=0;k<unroll;++k) {
            int offset=pos+k*step;
            V result=sum[k];
            if constexpr (Add) result=add(prior[k],result);
            if constexpr (Save) saved[offset]=result;
            publish(mc+offset,result);
        }
    }
    rendezvous(gate);
}
} // namespace

cudaError_t sum(bf* base, bf* multicast, int rows, int rank, int blocks,
                const bf* prefix, bf* saved, cudaStream_t stream) {
    if (!base || !multicast || (rows!=8192 && rows!=16384) || unsigned(rank)>=8 ||
        (blocks!=4 && blocks!=7 && blocks!=8 && blocks!=14) || (prefix && !saved) ||
        ((std::uintptr_t(base)|std::uintptr_t(multicast)|std::uintptr_t(prefix)|std::uintptr_t(saved))&15))
        return cudaErrorInvalidValue;
    const int n=rows*width/(8*8); // 8 ranks, 8 BF16 per vector
    if (n%(blocks*threads*unroll)) return cudaErrorInvalidValue;
    Gate gate{reinterpret_cast<U*>(base+flag_bytes/2),reinterpret_cast<U*>(multicast+flag_bytes/2)};
    V* ptr=reinterpret_cast<V*>(multicast)+rank*n;
    V* dst=reinterpret_cast<V*>(saved);
    if (prefix)
        pull<true,true><<<blocks,threads,0,stream>>>(gate,ptr,
            reinterpret_cast<const V*>(prefix)+rank*n,dst,n);
    else if (saved) pull<false,true><<<blocks,threads,0,stream>>>(gate,ptr,nullptr,dst,n);
    else pull<false,false><<<blocks,threads,0,stream>>>(gate,ptr,nullptr,nullptr,n);
    return cudaGetLastError();
}

cudaError_t sum_tile(bf* base, bf* multicast, int total, int first, int rank,
                     cudaStream_t stream) {
    constexpr int blocks=7, n=tile_rows*width/(8*8);
    static_assert(n%(blocks*threads*unroll)==0);
    if (!base || !multicast || unsigned(rank)>=8 ||
        ((std::uintptr_t(base)|std::uintptr_t(multicast))&15) ||
        (total!=8192 && total!=16384) || first<0 || first>total-tile_rows || first%tile_rows)
        return cudaErrorInvalidValue;
    Gate gate{reinterpret_cast<U*>(base+flag_bytes/2),reinterpret_cast<U*>(multicast+flag_bytes/2)};
    V* ptr=reinterpret_cast<V*>(multicast+first*width)+rank*n;
    pull<false,false><<<blocks,threads,0,stream>>>(gate,ptr,nullptr,nullptr,n);
    return cudaGetLastError();
}
} // namespace cloudsllm::reduce4
