#include "cloudsllm/front6.hpp"
#include <stdint.h>
#include <cuda_runtime.h>
#include <cuda_fp8.h>

namespace cloudsllm::front6 {
namespace {
__device__ __forceinline__ void publish6(uint4* dst,uint4 v) {
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0],{%1,%2,%3,%4};"
                 ::"l"(dst),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory");
}

// Keep int64 IDs up to fi_routes: no implicit packing or float conversion.
__global__ void routes6(const uint4* ids,const uint4* mix,uint4* out_ids,uint4* out_mix) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    publish6(out_ids+2*i,ids[2*i]);
    publish6(out_ids+2*i+1,ids[2*i+1]);
    publish6(out_mix+i,mix[i]);
    asm volatile("fence.proxy.alias;":::"memory");
}
struct alignas(32) Eight { float v[8]; };
struct alignas(16) Quant { uint16_t bytes[8]; };

// Same 16 elements per lane and two-lane E8M0 block as adapt.cu's
// front_mx3. A bounded persistent grid leaves SMs for the router.
__global__ __launch_bounds__(192)
void mx6(const float* __restrict__ src,uint4* q,uint8_t* s,int n) {
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x) {
        auto x=reinterpret_cast<const Eight*>(src);
        Eight a[2]={x[2*i],x[2*i+1]};
        float mx;
        #pragma unroll
        for(int j=0;j<2;j++) {
            const float* z=a[j].v;
            float lo=fmaxf(fmaxf(fabsf(z[0]),fabsf(z[1])),fmaxf(fabsf(z[2]),fabsf(z[3])));
            float hi=fmaxf(fmaxf(fabsf(z[4]),fabsf(z[5])),fmaxf(fabsf(z[6]),fabsf(z[7])));
            float v=fmaxf(lo,hi);
            mx=j?fmaxf(mx,v):v;
        }
        mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,1));
        unsigned raw=__float_as_uint(mx);
        unsigned e=raw>=0x7f800000u?254u:unsigned(max(1,int((raw+0x1fffffu)>>23)-8));
        float inv=__uint_as_float(e==254u?0x00400000u:((254u-e)<<23));
        Quant out;
        #pragma unroll
        for(int j=0;j<8;j++) {
            const float* p=a[j/4].v+(j%4)*2;
            float2 v=__fmul2_rn(make_float2(p[0],p[1]),make_float2(inv,inv));
            out.bytes[j]=__nv_cvt_float2_to_fp8x2(v,__NV_SATFINITE,__NV_E4M3);
        }
        publish6(q+i,*reinterpret_cast<const uint4*>(&out));
        unsigned pair=e|(__shfl_down_sync(~0u,e,2)<<8);
        unsigned four=pair|(__shfl_down_sync(~0u,pair,4)<<16);
        if(!(i&7))asm volatile("multimem.st.relaxed.sys.global.f32 [%0],%1;"
                              ::"l"(s+i/2),"r"(four):"memory");
    }
    asm volatile("fence.proxy.alias;":::"memory");
}
} // namespace

cudaError_t publish_mx(const float* x,std::uint8_t* mc,Panel p,int rank,cudaStream_t side) {
    if(!p.supported(16384) || unsigned(rank)>=Panel::ranks || !x || !mc ||
       (std::uintptr_t(x)&31) || (std::uintptr_t(mc)&15)) return cudaErrorInvalidValue;
    mx6<<<Panel::blocks,Panel::threads,0,side>>>(x,reinterpret_cast<uint4*>(mc+p.q(rank)),
        mc+p.scales(rank),p.rows()*(Panel::hidden/16));
    return cudaGetLastError();
}

cudaError_t publish_routes(const std::int64_t* ids,const float* weights,std::uint8_t* mc,
                           Panel p,int rank,cudaStream_t main) {
    if(!p.supported(16384) || unsigned(rank)>=Panel::ranks || !ids || !weights || !mc ||
       ((std::uintptr_t(ids)|std::uintptr_t(weights)|std::uintptr_t(mc))&15))
        return cudaErrorInvalidValue;
    routes6<<<p.rows()*(Panel::topk/4)/128,128,0,main>>>(
        reinterpret_cast<const uint4*>(ids),reinterpret_cast<const uint4*>(weights),
        reinterpret_cast<uint4*>(mc+p.ids(rank)),reinterpret_cast<uint4*>(mc+p.weights(rank)));
    return cudaGetLastError();
}
} // namespace cloudsllm::front6
