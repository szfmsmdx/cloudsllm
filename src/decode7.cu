#include "decode7.hpp"
#include <cstdint>

namespace cloudsllm::decode7 {
namespace {
using V=uint4;
using U=unsigned;
static_assert(width==residual3::hidden && sizeof(U)==4);
static_assert(audit_offset+stage_span<=residual3::narrow_rows*width);

// The residual3 gates are at offset 0, reduce4 at +64 KiB. Decode owns
// +128 KiB through +130 KiB plus 16 unicast counters, in either arena.
// Slots 0..9 belong to the cooperative kernel; slot 10 to the gate kernels.
struct Params {
    V* mc;
    U *flags,*remote,*epochs;
};

__device__ __forceinline__ void arrive(const Params& p,U goal) {
    const int pos=blockIdx.x*stride;
    auto start=clock64();
    asm volatile("multimem.red.release.sys.global.add.u32 [%0],1;"::"l"(p.remote+pos):"memory");
    // Signal via multicast, poll the same counter via its unicast alias.
    asm volatile("fence.proxy.alias;":::"memory");
    U value,tries=0;
    do {
        asm volatile("ld.acquire.sys.global.u32 %0,[%1];":"=r"(value):"l"(p.flags+pos):"memory");
        if(!(++tries&255) && clock64()-start>3000000000ull)
            asm volatile("trap;");
    } while(int(value-goal)<0);
}

__device__ __forceinline__ V read_sum(const V* addr) {
    V a;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                 :"=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"l"(addr):"memory");
    return a;
}
__device__ __forceinline__ void publish(V* addr,V a) {
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0],{%1,%2,%3,%4};"
                 ::"l"(addr),"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w):"memory");
}

// Each CTA synchronizes with its counterparts, never with unrelated CTAs.
// 10 * (8 * B) * 7 vectors = 112 * (5 * B), with no tail or warp intrinsics.
__global__ void reduce(const __grid_constant__ Params p) {
    asm volatile("fence.proxy.alias;":::"memory");
    __syncthreads();
    U ticket=0;
    if(threadIdx.x==0) {
        ticket=p.epochs[blockIdx.x];
        p.epochs[blockIdx.x]=ticket+16;
        arrive(p,ticket+8);
    }
    __syncthreads();
    asm volatile("fence.proxy.alias;":::"memory");
    int step=blockDim.x*gridDim.x;
    int pos=blockIdx.x*blockDim.x+threadIdx.x;
    V v[unroll];
    #pragma unroll
    for(int j=0;j<unroll;++j) v[j]=read_sum(p.mc+pos+j*step);
    #pragma unroll
    for(int j=0;j<unroll;++j) publish(p.mc+pos+j*step,v[j]);
    asm volatile("fence.proxy.alias;":::"memory");
    __syncthreads();
    if(threadIdx.x==0) arrive(p,ticket+16);
    __syncthreads();
    asm volatile("fence.proxy.alias;":::"memory");
}

// One CTA per grid, one writer to this rank's ticket. The sender of a
// later phase must have observed all eight arrivals in the previous phase.
// The modular comparison in arrive() remains valid across uint32 wrap.
__global__ void phase(const __grid_constant__ Params p) {
    if(threadIdx.x) return;
    U next=*p.epochs+ranks;
    *p.epochs=next;
    arrive(p,next);
    // Order the UC projection / MC reduction and MC result / UC consumer.
    // Keep this distinct from the signal's MC -> UC fence in arrive().
    asm volatile("fence.proxy.alias;":::"memory");
}

__device__ __forceinline__ U add_pair(U x,U y) {
    U z;
    asm("add.rn.bf16x2 %0,%1,%2;":"=r"(z):"r"(x),"r"(y));
    return z;
}

// No inter-CTA waits. Each 16-byte vector has exactly one owner among
// all ranks. The owner reads all eight values before publishing in place.
template<bool Add,bool Audit>
__global__ void panel(V* mc,const V* prior,V* raw) {
    int step=blockDim.x*gridDim.x;
    int pos=blockIdx.x*blockDim.x+threadIdx.x;
    V values[gate_unroll],prefix[gate_unroll];
    #pragma unroll
    for(int j=0;j<gate_unroll;++j) values[j]=read_sum(mc+pos+j*step);
    if constexpr(Audit) {
        #pragma unroll
        for(int j=0;j<gate_unroll;++j) publish(raw+pos+j*step,values[j]);
    }
    if constexpr(Add) {
        #pragma unroll
        for(int j=0;j<gate_unroll;++j) prefix[j]=prior[pos+j*step];
        // The sum has already rounded to BF16; keep a separate BF16 add.
        #pragma unroll
        for(int j=0;j<gate_unroll;++j) {
            V a=values[j],b=prefix[j];
            values[j]=make_uint4(add_pair(a.x,b.x),add_pair(a.y,b.y),
                                 add_pair(a.z,b.z),add_pair(a.w,b.w));
        }
    }
    #pragma unroll
    for(int j=0;j<gate_unroll;++j) publish(mc+pos+j*step,values[j]);
}

template<bool Audit>
cudaError_t gated(Params p,const V* prior,V* raw,int threads,cudaStream_t stream) {
    p.flags+=gate_slot*stride;
    p.remote+=gate_slot*stride;
    p.epochs+=gate_slot;
    // Ordinary stream dependencies (also direct CUDA Graph edges) are
    // required. Never enable programmatic early launch for these grids.
    phase<<<1,32,0,stream>>>(p);
    if(auto rc=cudaGetLastError();rc!=cudaSuccess) return rc;
    if(prior) panel<true,Audit><<<gate_blocks,threads,0,stream>>>(p.mc,prior,raw);
    else panel<false,Audit><<<gate_blocks,threads,0,stream>>>(p.mc,nullptr,raw);
    if(auto rc=cudaGetLastError();rc!=cudaSuccess) return rc;
    phase<<<1,32,0,stream>>>(p);
    return cudaGetLastError();
}

} // namespace

bool available(int rank) {
    if(unsigned(rank)>=ranks) return false;
    cudaDeviceProp prop{};
    if(cudaGetDeviceProperties(&prop,rank)!=cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return prop.major==10 && prop.minor==3 && prop.cooperativeLaunch &&
           prop.multiProcessorCount>=blocks;
}

cudaError_t pull(residual3::Arena a,Plan plan,int rank,cudaStream_t stream,
                 int layer,const ops::bf* previous,bool audit) {
    if(!plan.direct(layer) || unsigned(rank)>=ranks || !a.local || !a.multicast ||
       (a.capacity!=residual3::narrow_rows && a.capacity!=residual3::wide_rows) ||
       ((std::uintptr_t(a.local)|std::uintptr_t(a.multicast))&15))
        return cudaErrorInvalidValue;
    if(previous!=(plan.add(layer)?a.local+plan.offset(layer-1):nullptr))
        return cudaErrorInvalidValue;
    const int offset=a.signal_offset()+signal_bytes/2;
    auto* local=reinterpret_cast<U*>(a.local+offset);
    auto* multi=reinterpret_cast<U*>(a.multicast+offset);
    const int first=rank*plan.vectors();
    Params p{reinterpret_cast<V*>(a.multicast+plan.offset(layer))+first,
             local,multi,local+slots*stride};
    if(plan.gate) {
        auto* prior=previous?reinterpret_cast<const V*>(previous)+first:nullptr;
        if(audit) {
            auto* raw=reinterpret_cast<V*>(a.multicast+audit_offset)+first;
            return gated<true>(p,prior,raw,plan.threads(),stream);
        }
        return gated<false>(p,prior,nullptr,plan.threads(),stream);
    }
    void* args[]={&p};
    return cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(reduce),
                                       dim3(blocks),dim3(plan.threads()),args,0,stream);
}
} // namespace cloudsllm::decode7
