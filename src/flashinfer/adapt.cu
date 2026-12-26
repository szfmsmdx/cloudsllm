// Kimi EP2 x TP4 layout and optional reduction kernels. No framework headers.
#include "adapt.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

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

extern "C" int fi_front(const float* x, int stride, FiRun* a) {
    if (!a || !x || !a->xq || !a->xs || a->precision != 2 || stride < H ||
        a->tokens < 1 || a->tokens > 8192) return int(cudaErrorInvalidValue);
    auto stream = static_cast<cudaStream_t>(a->stream);
    quantize_front<<<a->tokens*(H/128),128,0,stream>>>(
        x, stride, static_cast<uint8_t*>(a->xq), static_cast<uint8_t*>(a->xs));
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
    if (!ids || !mix || !a || !a->ids || !a->mix || a->tokens < 1 || a->tokens > 8192)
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
