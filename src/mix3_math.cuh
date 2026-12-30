#pragma once
#include "cloudsllm/residual3.cuh"
#include <cstring>
#include <cstdint>

namespace cloudsllm::residual3 {
using ops::Mix;
namespace {
constexpr int Hidden=7168, Items=14;
using Pair = __nv_bfloat162;
constexpr int Threads=256;
constexpr int RowBytes=Hidden*sizeof(bf);
static_assert(Threads*2*Items==Hidden && (RowBytes%128)==0);

__device__ __forceinline__ unsigned address(const void* p){
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void await_slot(unsigned addr,int phase){
    int ready;
    do {
        asm volatile("{.reg .pred p; "
                     "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p,[%1],%2; "
                     "selp.u32 %0,1,0,p;}"
                     :"=r"(ready):"r"(addr),"r"(phase):"memory");
    } while(!ready);
}

template<int S>
__device__ __forceinline__ void load_slot(const Mix &a, unsigned barrier,
        Pair* buf,int row,int start){
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"
                 ::"r"(barrier),"n"(S*RowBytes):"memory");
    #pragma unroll
    for(int j=0;j<S;++j){
        const bf* src=a.residual[start+j]+row*Hidden;
        auto dest=address(buf+j*(Hidden/2));
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
                     "[%0],[%1],%2,[%3];"
                     ::"r"(dest),"l"(src),"n"(RowBytes),"r"(barrier):"memory");
    }
}

__device__ __forceinline__ float half_sum(float v){
    #pragma unroll
    for(int d=8;d;d>>=1)v+=__shfl_xor_sync(0xffffffffu,v,d);
    return v;
}

__device__ __forceinline__ float2 fma2(float2 a,float2 b,float2 c){
    float2 d;
    asm("{.reg .b64 x,y,z,t;"
        "mov.b64 x,{%2,%3}; mov.b64 y,{%4,%5}; mov.b64 z,{%6,%7};"
        "fma.rn.f32x2 t,x,y,z; mov.b64 {%0,%1},t;}"
        :"=f"(d.x),"=f"(d.y):"f"(a.x),"f"(a.y),"f"(b.x),"f"(b.y),"f"(c.x),"f"(c.y));
    return d;
}
// Preserve the two BF16 bit patterns in a single word. The conventional
// unpack in the SM103a disassembly generated a byte permutation followed
// by two shifts, rather than this shift and mask.
__device__ __forceinline__ float2 unpack(Pair value){
    unsigned u;
    memcpy(&u,&value,sizeof u);
    return make_float2(__uint_as_float(u<<16),__uint_as_float(u&0xffff0000u));
}
__device__ __forceinline__ float2 mul2(float2 a,float2 b){
    float2 d;
    asm("{.reg .b64 x,y,t;"
        "mov.b64 x,{%2,%3}; mov.b64 y,{%4,%5};"
        "mul.rn.f32x2 t,x,y; mov.b64 {%0,%1},t;}"
        :"=f"(d.x),"=f"(d.y):"f"(a.x),"f"(a.y),"f"(b.x),"f"(b.y));
    return d;
}
// One physical warp produces two partials per residual. Each represents
// 32 consecutive values, reduced using the logical 16,8,4,2,1 XOR order.
template<bool VectorTree>
__device__ __forceinline__ float combine_pair(float (&v)[2]){
    float x=v[0],y=v[1];
    #pragma unroll
    for(int d=8;d;d>>=1){
        float u=__shfl_xor_sync(0xffffffffu,x,d),w=__shfl_xor_sync(0xffffffffu,y,d);
        if constexpr(VectorTree)asm("{.reg .b64 a,b,c;"
            "mov.b64 a,{%0,%1};mov.b64 b,{%2,%3};"
            "add.rn.f32x2 c,a,b;mov.b64 {%0,%1},c;}"
            :"+f"(x),"+f"(y):"f"(u),"f"(w));
        else{x+=u;y+=w;}
    }
    return x+y;
}
template<bool VectorTree>
__device__ __forceinline__ void partial(const Pair* src, const float2 (&q)[Items],
                                        Pair (&v)[Items],float* sums){
    float d[2]={}, ss[2]={};
    int t=threadIdx.x;
    #pragma unroll
    for(int i=0;i<Items;++i){
        Pair p=src[t+i*Threads];
        v[i]=p;
        float2 x=unpack(p);
        float2 a=fma2(x,q[i],make_float2(d[0],d[1]));
        float2 b=fma2(x,x,make_float2(ss[0],ss[1]));
        d[0]=a.x; d[1]=a.y; ss[0]=b.x; ss[1]=b.y;
    }
    float dot=combine_pair<VectorTree>(d);
    float sq=combine_pair<VectorTree>(ss);
    if(!(t&15)){
        sums[t/16]=dot;
        sums[t/16+16]=sq;
    }
}

// Each lane of the lead warp reduces one residual.  Four vector loads
// reproduce the second 16-way XOR tree; no regrouping of the summands.
__device__ __forceinline__ float sum16(const float* values){
    const auto* u=reinterpret_cast<const float4*>(values);
    float4 a=u[0],b=u[1],c=u[2],d=u[3];
    float x=(a.x+c.x)+(b.x+d.x);
    float y=(a.y+c.y)+(b.y+d.y);
    float z=(a.z+c.z)+(b.z+d.z);
    float w=(a.w+c.w)+(b.w+d.w);
    return (x+z)+(y+w);
}
template<int K>
__device__ __forceinline__ void direct(const float (&parts)[K][36],float* prob){
    int lane=threadIdx.x;
    float z=-3.402823466e38f;
    if(lane<K){
        float d=sum16(parts[lane]),ss=sum16(parts[lane]+16);
        z=d*rsqrtf(ss/Hidden+1e-5f);
    }
    float maximum;
    asm("redux.sync.max.f32 %0,%1,0xffffffff;":"=f"(maximum):"f"(z));
    // Warp maximum, but the denominator is ordered, not a tree sum.
    float e=expf(z-maximum),sum=0;
    #pragma unroll
    for(int i=0;i<K;++i)sum+=__shfl_sync(0xffffffffu,e,i);
    if(lane<K)prob[lane]=e/sum;
}
} // namespace
} // namespace cloudsllm::residual3
