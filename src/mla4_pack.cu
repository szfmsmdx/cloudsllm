#include "mla4_pack.cuh"
#include "mla4.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace {
// Four consecutive heads: 288 aligned 16-byte BF16 loads and 8-byte
// E4M3 stores per CTA. Avoid the BF16 concat, clamp and pad initialization.
__global__ void pack4(const uint4* __restrict__ nope,const uint4* __restrict__ full,
                      uint2* __restrict__ out,int n) {
    int row=blockIdx.x/32;
    int head=(blockIdx.x%32)*4+threadIdx.x/72;
    int packet=threadIdx.x%72;
    uint2 packed{};
    if(head<96) {
        uint4 raw=packet<64 ? nope[(head*n+row)*64+packet] :
                               full[(row*96+head)*24+16+packet-64];
        auto from=reinterpret_cast<const __nv_bfloat162*>(&raw);
        auto to=reinterpret_cast<__nv_fp8x2_e4m3*>(&packed);
        // E4M3 RNE + SATFINITE implements clamp(-448,448) then cast.
        #pragma unroll
        for(int j=0;j<4;j++)to[j]=__nv_fp8x2_e4m3(from[j]);
    }
    out[blockIdx.x*288+threadIdx.x]=packed;
}
}

extern "C" cudaError_t cloudsllm_mla4_pack(const void* nope,const void* full,
                                           void* out,int n,cudaStream_t stream) {
    if(!nope || !full || !out || (n!=1024 && n!=2048 && !Mla4::small(n)) ||
       ((uintptr_t(nope)|uintptr_t(full)|uintptr_t(out))&15))return cudaErrorInvalidValue;
    pack4<<<32*n,288,0,stream>>>(static_cast<const uint4*>(nope),
                                  static_cast<const uint4*>(full),static_cast<uint2*>(out),n);
    return cudaGetLastError();
}
