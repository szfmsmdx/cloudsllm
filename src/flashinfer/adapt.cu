// Kimi EP2 x TP4 layout and optional reduction kernels. No framework headers.
#include "adapt.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdio>
#include <cstdlib>

namespace {
constexpr int H = 3584, I = 768, K = 16;
using BF = __nv_bfloat16;

// MajorK with a 128-row epilogue. Within each group of 32 rows,
// undo a logical [8,4] -> [4,8] transpose, then locate the projection.
// Original local W and S are each [experts,3,H*I/divisor] in W1,W2,W3 order.
template<bool FC1>
__device__ int source_row(int r) {
    int u = (r & ~31) + 4*(r & 7) + ((r >> 3) & 3);
    if constexpr (FC1) return (u & 1 ? 0 : 2*I) + u/2; // alternating up,gate
    return H + u;
}

template<bool FC1>
__global__ void pack_weight(const uint4* src, uint4* dst) {
    constexpr int R = FC1 ? I*2 : H;
    constexpr int N = (FC1 ? H : I)/32; // 16-byte words
    int e = blockIdx.y;
    int row = blockIdx.x, c = threadIdx.x;
    if (c < N) dst[(e*R + row)*N + c] =
        src[e*(3*H*I/32) + source_row<FC1>(row)*N + c];
}

template<bool FC1>
__global__ void pack_scale(const uint32_t* src, uint32_t* dst) {
    constexpr int R = FC1 ? I*2 : H;
    constexpr int N = (FC1 ? H : I)/128; // 4 consecutive E8M0 values
    int e = blockIdx.y;
    int j = threadIdx.x;
    int row = 128*(blockIdx.x/N) + 32*(j%4) + j/4;
    uint32_t word = src[e*(3*H*I/128) + source_row<FC1>(row)*N + blockIdx.x%N];
    dst[e*R*N + blockIdx.x*128 + j] = word;
}

template<bool Wide>
__global__ void reduce_moe(const BF* __restrict__ partials, const int* __restrict__ perm,
                           const void* __restrict__ mix, float4* dst, int rows) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    float4 v{};
    #pragma unroll
    for (int j=0; j<K; ++j) {
        const int p = perm[t*K+j];
        if (p == -1) continue; // owned by the other EP group
        if (p < 0 || p >= rows) {
            v.x = __int_as_float(0x7fc00000);
            break;
        }
        const float coefficient = Wide ? static_cast<const float*>(mix)[t*K+j]
                                       : __bfloat162float(static_cast<const BF*>(mix)[t*K+j]);
        const BF* src = partials + p*H + c*4;
        v.x = fmaf(__bfloat162float(src[0]), coefficient, v.x);
        v.y = fmaf(__bfloat162float(src[1]), coefficient, v.y);
        v.z = fmaf(__bfloat162float(src[2]), coefficient, v.z);
        v.w = fmaf(__bfloat162float(src[3]), coefficient, v.w);
    }
    dst[t*(H/4)+c] = v;
}

// Optional strided FP32 latent -> linear groups of 32, no BF16 round trip.
// The per-warp maximum picks the smallest normal power of two covering E4M3.
__global__ void quantize_front(const float* src, int stride, uint8_t* dst, uint8_t* scales) {
    int flat = blockIdx.x*blockDim.x + threadIdx.x;
    int tid = threadIdx.x & 31;
    float v = src[(flat/H)*stride + flat%H];
    float amax = fabsf(v);
    #pragma unroll
    for (int n=16; n; n/=2) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu,amax,n));
    unsigned sf = (__float_as_uint(amax / 448.0f) + 0x7fffffu) >> 23;
    sf = max(1u, min(254u, sf));
    float scaled = ldexpf(v, 127 - int(sf));
    dst[flat] = __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3);
    if (!tid) scales[flat/32] = uint8_t(sf);
}

// MX3: candidate schedules 17, 22 and 29 (SM103). Each warp covers
// an integral number of 32-value groups, including in the final CTA.
struct alignas(32) Eight { float v[8]; };
template<int Items> struct alignas(Items) Encoded { uint16_t bytes[Items/2]; };
template<int Items,int Threads,bool Dense,bool Publish=false>
__global__ __launch_bounds__(Threads)
void front_mx3(const float* __restrict__ x,int stride,uint8_t* __restrict__ q,
               uint8_t* __restrict__ s,int n) {
    constexpr int lanes=32/Items, width=H/Items;
    static_assert((Items==8 || Items==16) && !(width%32) && !(Threads%32));
    const int i=blockIdx.x*Threads+threadIdx.x;
    if(i>=n)return;
    const int pos=Dense?i*Items:(i/width)*stride+(i%width)*Items;
    auto src=reinterpret_cast<const Eight*>(x+pos);
    if constexpr(!Publish) asm volatile("griddepcontrol.wait;":::"memory");
    Eight a[Items/8];
    float mx;
    #pragma unroll
    for(int j=0;j<Items/8;j++) {
        a[j]=src[j];
        const float* z=a[j].v;
        float lo=fmaxf(fmaxf(fabsf(z[0]),fabsf(z[1])),fmaxf(fabsf(z[2]),fabsf(z[3])));
        float hi=fmaxf(fmaxf(fabsf(z[4]),fabsf(z[5])),fmaxf(fabsf(z[6]),fabsf(z[7])));
        // Do not include zero in the reduction: an all-NaN group stays NaN.
        float v=fmaxf(lo,hi);
        mx=j?fmaxf(mx,v):v;
    }
    #pragma unroll
    for(int d=lanes/2;d;d>>=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,d));
    // 448 = 1.75 * 2^8. Round up only for a significand greater
    // than 1.75. Match quantize_front's clamp for zero, infinity and NaN.
    unsigned raw=__float_as_uint(mx);
    unsigned e=raw>=0x7f800000u ? 254u : unsigned(max(1,int((raw+0x1fffffu)>>23)-8));
    float inv=__uint_as_float(e==254u ? 0x00400000u : ((254u-e)<<23));
    Encoded<Items> out;
    #pragma unroll
    for(int j=0;j<Items/2;j++) {
        const float* p=a[j/4].v+(j%4)*2;
        float2 v=__fmul2_rn(make_float2(p[0],p[1]),make_float2(inv,inv));
        out.bytes[j]=__nv_cvt_float2_to_fp8x2(v,__NV_SATFINITE,__NV_E4M3);
    }
    if constexpr(Publish) {
        static_assert(Items==16 && Dense);
        uint4 word=*reinterpret_cast<const uint4*>(&out);
        asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0],{%1,%2,%3,%4};"
                     ::"l"(q+i*16),"r"(word.x),"r"(word.y),"r"(word.z),"r"(word.w):"memory");
        // Two adjacent lanes have the same exponent. Pack four consecutive
        // groups into the minimum multicast transaction (one 32-bit store).
        unsigned pair=e|(__shfl_down_sync(~0u,e,2)<<8);
        unsigned four=pair|(__shfl_down_sync(~0u,pair,4)<<16);
        if(!(i&7))asm volatile("multimem.st.relaxed.sys.global.f32 [%0],%1;"
                              ::"l"(s+i/2),"r"(four):"memory");
        asm volatile("fence.proxy.alias;":::"memory");
    } else {
        reinterpret_cast<Encoded<Items>*>(q)[i]=out;
        if(!(i&(lanes-1)))s[i/lanes]=uint8_t(e);
        asm volatile("griddepcontrol.launch_dependents;":::"memory");
    }
}

template<int Items,int Threads>
cudaError_t launch_mx3(const float* x,int stride,uint8_t* q,uint8_t* s,int rows,cudaStream_t stream) {
    const int n=rows*(H/Items);
    cudaLaunchAttribute attr{};
    attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed=1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim=dim3((n+Threads-1)/Threads);
    cfg.blockDim=dim3(Threads);
    cfg.stream=stream;
    cfg.attrs=&attr;
    cfg.numAttrs=1;
    if(stride==H)
        return cudaLaunchKernelEx(&cfg,front_mx3<Items,Threads,true>,x,stride,q,s,n);
    return cudaLaunchKernelEx(&cfg,front_mx3<Items,Threads,false>,x,stride,q,s,n);
}

// Audit only: run the original kernel unchanged on the same activation.
// One temporary allocation, one host synchronization, no writes to FI's arena.
__global__ void first_diff(const uint8_t* ref,const uint8_t* q,const uint8_t* s,
                           unsigned n,unsigned* first) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n+n/32 && ref[i]!=(i<n?q[i]:s[i-n]))atomicMin(first,i);
}

cudaError_t audit_mx3(const float* x,int stride,uint8_t* q,uint8_t* s,int rows,cudaStream_t stream) {
    cudaStreamCaptureStatus capture;
    auto rc=cudaStreamIsCapturing(stream,&capture);
    if(rc!=cudaSuccess)return rc;
    if(capture!=cudaStreamCaptureStatusNone)return cudaErrorStreamCaptureUnsupported;
    const unsigned n=rows*H, bytes=n+n/32;
    uint8_t* ref=nullptr;
    rc=cudaMallocAsync(&ref,bytes+sizeof(unsigned),stream);
    if(rc!=cudaSuccess)return rc;
    auto first=reinterpret_cast<unsigned*>(ref+bytes);
    unsigned mismatch=~0u;
    quantize_front<<<n/128,128,0,stream>>>(x,stride,ref,ref+n);
    rc=cudaGetLastError();
    if(rc==cudaSuccess)rc=cudaMemsetAsync(first,0xff,sizeof(unsigned),stream);
    if(rc==cudaSuccess) {
        first_diff<<<(bytes+255)/256,256,0,stream>>>(ref,q,s,n,first);
        rc=cudaGetLastError();
    }
    if(rc==cudaSuccess)
        rc=cudaMemcpyAsync(&mismatch,first,sizeof(unsigned),cudaMemcpyDeviceToHost,stream);
    auto released=cudaFreeAsync(ref,stream);
    if(rc==cudaSuccess)rc=cudaStreamSynchronize(stream);
    if(rc!=cudaSuccess)return rc;
    if(released!=cudaSuccess)return released;
    if(mismatch!=~0u) {
        std::fprintf(stderr,"[mx3] M=%d mismatch %s byte=%u\n",
                     rows,mismatch<n?"q":"scale",mismatch<n?mismatch:mismatch-n);
        return cudaErrorUnknown;
    }
    return cudaSuccess;
}

bool enabled(const char* key) {
    auto v=std::getenv(key);
    return v && v[0]=='1' && v[1]=='\0';
}
} // namespace

extern "C" int fi_pack(const void* w, const void* s, void* w13, void* s13, void* w2, void* s2,
                       int experts, cudaStream_t stream) {
    if (!w || !s || !w13 || !s13 || !w2 || !s2 || experts < 1 || experts > 448)
        return int(cudaErrorInvalidValue);
    pack_weight<true><<<dim3(I*2,experts),128,0,stream>>>(
        static_cast<const uint4*>(w), static_cast<uint4*>(w13));
    pack_weight<false><<<dim3(H,experts),32,0,stream>>>(
        static_cast<const uint4*>(w), static_cast<uint4*>(w2));
    pack_scale<true><<<dim3(2*I*H/(128*128),experts),128,0,stream>>>(
        static_cast<const uint32_t*>(s), static_cast<uint32_t*>(s13));
    pack_scale<false><<<dim3(I*H/(128*128),experts),128,0,stream>>>(
        static_cast<const uint32_t*>(s), static_cast<uint32_t*>(s2));
    return int(cudaGetLastError());
}

extern "C" int fi_reduce(const FiRun* a, float* output) {
    if (!a || !a->deferred || !a->partials || !a->permutation || !output || !a->mix ||
        a->tokens <= 0 || a->tokens > 8192 || a->rows <= 0 || a->rows > INT32_MAX/H)
        return int(cudaErrorInvalidValue);
    dim3 grid(H/(4*128),a->tokens);
    auto stream = static_cast<cudaStream_t>(a->stream);
    auto p = static_cast<const BF*>(a->partials);
    auto map = static_cast<const int*>(a->permutation);
    auto out = reinterpret_cast<float4*>(output);
    if (a->route == 1) reduce_moe<true><<<grid,128,0,stream>>>(p,map,a->mix,out,a->rows);
    else reduce_moe<false><<<grid,128,0,stream>>>(p,map,a->mix,out,a->rows);
    return int(cudaGetLastError());
}

static int front(const float* x, int stride, FiRun* a, bool wide4) {
    if (!a || !x || !a->xq || !a->xs || a->precision != 2 || stride < H ||
        a->tokens < 1 || (wide4 ? (a->tokens!=8192 && a->tokens!=16384) : a->tokens>8192))
        return int(cudaErrorInvalidValue);
    auto stream = static_cast<cudaStream_t>(a->stream);
    int m=a->tokens;
    int slot=m==5 ? 0 : m==40 ? 1 : m==120 ? 2 : m==240 ? 3 :
             m==2048 ? 4 : m==4096 ? 5 : wide4 ? (m==8192 ? 6 : 7) : -1;
    // Extend schedule 17 only for explicitly tested rows. Keep the
    // original MX3 switch, alignment checks, and byte-level shadow below.
    constexpr int first7=150, last7=215, step7=5, slots7=(last7-first7)/step7+1;
    if(m>=first7 && m<=last7 && (m-first7)%step7==0 && enabled("CLOUDSLLM_MX7"))
        slot=8+(m-first7)/step7;
    if(slot>=0 && !(stride%8) && !(uintptr_t(x)&31) &&
       !(uintptr_t(a->xq)&(m<=240?7:15)) && enabled("CLOUDSLLM_MX3")) {
        auto q=static_cast<uint8_t*>(a->xq), s=static_cast<uint8_t*>(a->xs);
        auto rc=m<=240 ? launch_mx3<8,256>(x,stride,q,s,m,stream) :
                m==2048 ? launch_mx3<16,384>(x,stride,q,s,m,stream) :
                          launch_mx3<16,192>(x,stride,q,s,m,stream);
        if(rc!=cudaSuccess)return int(rc);
        bool audit=enabled("CLOUDSLLM_MX3_SHADOW");
        if(audit) {
            rc=audit_mx3(x,stride,q,s,m,stream);
            if(rc!=cudaSuccess)return int(rc);
        }
        // FI has a single serial stream per rank. 92 is one full MoE pass.
        static thread_local unsigned hit[2][8+slots7]{};
        auto count=++hit[int(audit)][slot];
        if(count==1 || (audit && (count==92 || count==93))) {
            int device=-1;
            rc=cudaGetDevice(&device);
            if(rc!=cudaSuccess)return int(rc);
            std::fprintf(stderr,"[%s] device=%d M=%d mode=%d stride=%d shadow=%d count=%u\n",
                         slot<8?"mx3":"mx7",device,m,m<=240?17:m==2048?22:29,stride,int(audit),count);
        }
        return int(cudaSuccess);
    }
    quantize_front<<<a->tokens*(H/128),128,0,stream>>>(
        x, stride, static_cast<uint8_t*>(a->xq), static_cast<uint8_t*>(a->xs));
    return int(cudaGetLastError());
}

extern "C" int fi_front(const float* x, int stride, FiRun* a) {
    return front(x,stride,a,false);
}

extern "C" int fi_front4(const float* x, int stride, FiRun* a) {
    return front(x,stride,a,true);
}

extern "C" int fi_latent4(const float* x,uint8_t* q,uint8_t* s,int rows,int multicast,
                          cudaStream_t stream) {
    if (!x || !q || !s || (rows!=1024 && rows!=2048) || (uintptr_t(x)&31) ||
        (uintptr_t(q)&15) || (uintptr_t(s)&3) || (multicast!=0 && multicast!=1))
        return int(cudaErrorInvalidValue);
    if (!multicast) return int(launch_mx3<16,192>(x,H,q,s,rows,stream));
    int n=rows*(H/16);
    front_mx3<16,192,true,true><<<(n+191)/192,192,0,stream>>>(x,H,q,s,n);
    return int(cudaGetLastError());
}

extern "C" uint64_t fi_adapt_signature() { return fi_signature; }

namespace {
template<int Mode>
__global__ void encode_routes(const int64_t* ids, const float* mix, int* out, BF* coeff, int n) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    int id = int(ids[i]);
    if constexpr (Mode == 2) {
        out[i] = (id << 16) | __bfloat16_as_ushort(__float2bfloat16_rn(mix[i]));
    } else {
        out[i] = id;
        if constexpr (Mode == 0) coeff[i] = __float2bfloat16_rn(mix[i]);
        // Mode 1 borrows the original FP32 mix buffer.
    }
}
} // namespace

extern "C" int fi_routes(const int64_t* ids, const float* mix, FiRun* a) {
    if (!ids || !mix || !a || !a->ids || !a->mix || a->tokens < 1 ||
        (a->tokens > 8192 && !(a->tokens==16384 && a->route==1 && a->precision==2 && !a->deferred)))
        return int(cudaErrorInvalidValue);
    auto stream = static_cast<cudaStream_t>(a->stream);
    auto out = static_cast<int*>(a->ids);
    auto coeff = static_cast<BF*>(a->mix);
    int n = a->tokens*K, blocks = (n+255)/256;
    if (a->route == 2) encode_routes<2><<<blocks,256,0,stream>>>(ids,mix,out,coeff,n);
    else if (a->route == 1 && a->mix == mix)
        encode_routes<1><<<blocks,256,0,stream>>>(ids,mix,out,coeff,n);
    else if (a->route == 0)
        encode_routes<0><<<blocks,256,0,stream>>>(ids,mix,out,coeff,n);
    else return int(cudaErrorInvalidValue);
    return int(cudaGetLastError());
}
