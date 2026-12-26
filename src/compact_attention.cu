#include "cloudsllm/compact_attention.cuh"

#include <math_constants.h>
#include <cstdint>

namespace cloudsllm::dcp {
namespace {
using B = __nv_bfloat16;
constexpr int heads = 96, dim = 576, value_dim = 512, warps = 8;
constexpr float scale = 0.07216878364870322f;  // 1 / sqrt(192)

__device__ __forceinline__ unsigned pack(float x, float y) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x)) |
           (unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(y))) << 16);
}

__device__ __forceinline__ float low(unsigned pair) {
    return __bfloat162float(__ushort_as_bfloat16(pair & 65535));
}

__device__ __forceinline__ float high(unsigned pair) {
    return __bfloat162float(__ushort_as_bfloat16(pair >> 16));
}

template<bool Max>
__device__ __forceinline__ float merge(float x, float y) {
    return Max ? fmaxf(x, y) : x + y;
}

template<bool Max, int Width>
__device__ __forceinline__ float reduce(float x) {
#pragma unroll
    for (int d = Width / 2; d; d /= 2)
        x = merge<Max>(x, __shfl_xor_sync(0xffffffffu, x, d));
    return x;
}

template<bool Max>
__device__ __forceinline__ float block_reduce(float x, float* shared) {
    x = reduce<Max, 32>(x);
    if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = x;
    __syncthreads();
    x = reduce<Max, warps>(shared[threadIdx.x % warps]);
    __syncthreads();
    return x;
}

// In-place logits -> probabilities, one CTA per head. Avoid ever computing
// -inf - -inf on fully masked (including padded DCP rank) rows.
__global__ void normalize(B* data, const bool* mask, int count) {
    const int h = blockIdx.x;
    data += h * count;
    mask += (h / heads) * count;
    __shared__ float scratch[warps];
    float scores[8], peak = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int k = threadIdx.x + 256 * i;
        scores[i] = k < count && !mask[k] ? float(data[k]) * scale : -CUDART_INF_F;
        peak = fmaxf(peak, scores[i]);
    }
    peak = block_reduce<true>(peak, scratch);
    if (peak == -CUDART_INF_F) peak = 0;
    float total = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        scores[i] = expf(scores[i] - peak);
        total += scores[i];
    }
    total = block_reduce<false>(total, scratch);
    const float inv = total > 0 ? 1.f / total : 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int k = threadIdx.x + 256 * i;
        if (k < count) data[k] = __float2bfloat16_rn(scores[i] * inv);
    }
}

__device__ __forceinline__ void mma(float4& c, uint4 a, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned transpose(unsigned x) {
    unsigned result;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(result) : "r"(x));
    return result;
}

// A four-lane subgroup owns two heads eight rows apart. Reduce by subgroup,
// then combine the eight warp partials without a global scratch tensor.
template<bool Max>
__device__ __forceinline__ float2 head_reduce(float2 x, float2 (&tmp)[8][warps]) {
    const int row = threadIdx.x / 4, lane = threadIdx.x % 4;
    x = {reduce<Max, 4>(x.x), reduce<Max, 4>(x.y)};
    if (!lane) tmp[row][threadIdx.y] = x;
    __syncthreads();
    const float2 a = tmp[row][lane], b = tmp[row][lane + 4];
    x = {reduce<Max, 4>(merge<Max>(a.x, b.x)), reduce<Max, 4>(merge<Max>(a.y, b.y))};
    __syncthreads();
    return x;
}

__device__ __forceinline__ float4 exponentials(uint2 logits, float2 peak) {
    // Keep only the two BF16 pairs live between softmax and PV. Otherwise
    // common-subexpression elimination retains 128 exponentials per thread.
    asm volatile("" : "+r"(logits.x), "+r"(logits.y));
    return {expf(__fmul_rn(low(logits.x), scale) - peak.x),
            expf(__fmul_rn(high(logits.x), scale) - peak.x),
            expf(__fmul_rn(low(logits.y), scale) - peak.y),
            expf(__fmul_rn(high(logits.y), scale) - peak.y)};
}

__device__ __forceinline__ uint4 vector(const B* base, int column) {
    return *reinterpret_cast<const uint4*>(base + column);
}

// One CTA covers 16 heads. Preserve the reference rounding points: BF16
// before scaling QK and again after normalization, FP32 for both accumulators.
// The second pass rereads 512 value columns, without writing global logits.
template<int Groups>
__global__ void attend(const B* q, const B* kv, const bool* mask, B* output, int count) {
    constexpr int keys = 256, strips = dim / 32;
    const int h = blockIdx.y * heads + blockIdx.x * 16;
    q += h * dim;
    kv += blockIdx.y * count * dim;
    mask += blockIdx.y * count;
    output += h * value_dim;
    const int lane = threadIdx.x, warp = threadIdx.y, row = lane / 4, pair = lane % 4;
    __shared__ uint4 query[strips][2][32];
    __shared__ float2 partial[8][warps];
    __shared__ unsigned probs[16][keys / 2 + 4];
    for (int i = warp; i < strips * 2; i += warps)
        query[i / 2][i % 2][lane] = vector(q + (row + 8 * (i % 2)) * dim,
                                           i / 2 * 32 + pair * 8);
    __syncthreads();

    uint2 logits[Groups][4];
    float2 peak{-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        const int start = g * keys + warp * 8;
        float4 dot[4]{};
#pragma unroll 1
        for (int k = 0; k < strips; ++k) {
            const uint4 a = query[k][0][lane], b = query[k][1][lane];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int key = start + j * 64 + row;
                const auto x = key < count ? vector(kv + key * dim, k * 32 + pair * 8) : uint4{};
                mma(dot[j], {a.x, b.x, a.y, b.y}, x.x, x.y);
                mma(dot[j], {a.z, b.z, a.w, b.w}, x.z, x.w);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int key = start + j * 64 + pair * 2;
            const bool x = key < count && !mask[key], y = key + 1 < count && !mask[key + 1];
            const uint2 values{pack(x ? dot[j].x : -CUDART_INF_F, y ? dot[j].y : -CUDART_INF_F),
                               pack(x ? dot[j].z : -CUDART_INF_F, y ? dot[j].w : -CUDART_INF_F)};
            logits[g][j] = values;
            peak.x = fmaxf(peak.x, fmaxf(low(values.x), high(values.x)));
            peak.y = fmaxf(peak.y, fmaxf(low(values.y), high(values.y)));
        }
    }
    peak = head_reduce<true>(peak, partial);
    peak.x = peak.x == -CUDART_INF_F ? 0 : peak.x * scale;
    peak.y = peak.y == -CUDART_INF_F ? 0 : peak.y * scale;

    float2 sum{};
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            auto z = exponentials(logits[g][j], peak);
            sum.x += z.x + z.y;
            sum.y += z.z + z.w;
        }
    }
    sum = head_reduce<false>(sum, partial);
    const float2 inv{sum.x > 0 ? 1 / sum.x : 0, sum.y > 0 ? 1 / sum.y : 0};

    float4 acc[2][4]{};
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto z = exponentials(logits[g][j], peak);
            const int index = warp * 4 + j * 32 + pair;
            probs[row][index] = pack(z.x * inv.x, z.y * inv.x);
            probs[row + 8][index] = pack(z.z * inv.y, z.w * inv.y);
        }
        __syncthreads();
        // Each warp now owns 64 output columns over all 16 heads. Load
        // adjacent BF16 vectors, then transpose 8x8 fragments in registers.
#pragma unroll 1
        for (int k = 0; k < keys && g * keys + k < count; k += 16) {
            const int i = k / 2 + pair, r = g * keys + k + row;
            const uint4 a{probs[row][i], probs[row + 8][i], probs[row][i+4], probs[row + 8][i+4]};
            const bool v0 = r < count && !mask[r], v1 = r + 8 < count && !mask[r + 8];
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                const int col = warp * 64 + part * 32 + pair * 8;
                const auto x = v0 ? vector(kv + r * dim, col) : uint4{};
                const auto y = v1 ? vector(kv + (r + 8) * dim, col) : uint4{};
                mma(acc[part][0], a, transpose(x.x), transpose(y.x));
                mma(acc[part][1], a, transpose(x.y), transpose(y.y));
                mma(acc[part][2], a, transpose(x.z), transpose(y.z));
                mma(acc[part][3], a, transpose(x.w), transpose(y.w));
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        const int col = warp * 64 + part * 32 + pair * 8;
        const auto& c = acc[part];
        *reinterpret_cast<uint4*>(output + row * value_dim + col) =
            {pack(c[0].x,c[0].y), pack(c[1].x,c[1].y), pack(c[2].x,c[2].y), pack(c[3].x,c[3].y)};
        *reinterpret_cast<uint4*>(output + (row+8) * value_dim + col) =
            {pack(c[0].z,c[0].w), pack(c[1].z,c[1].w), pack(c[2].z,c[2].w), pack(c[3].z,c[3].w)};
    }
}

bool valid(int rows, int count) {
    return rows > 0 && rows <= 256 && count > 0 && count <= 2048;
}
} // namespace

extern "C" cudaError_t compact_softmax(B* scores, const bool* invalid, int rows, int count,
                                       cudaStream_t stream) {
    if (!scores || !invalid || !valid(rows, count)) return cudaErrorInvalidValue;
    normalize<<<rows * heads, 256, 0, stream>>>(scores, invalid, count);
    return cudaGetLastError();
}

extern "C" cudaError_t compact_attention(const B* q, const B* selected, const bool* invalid,
                                         B* out, int rows, int count, cudaStream_t stream) {
    if (!q || !selected || !invalid || !out || !valid(rows, count) ||
        ((reinterpret_cast<std::uintptr_t>(q) | reinterpret_cast<std::uintptr_t>(selected) |
          reinterpret_cast<std::uintptr_t>(out)) & 15)) return cudaErrorInvalidValue;
    const dim3 grid(heads / 16, rows), block(32, warps);
    if (count <= 256) attend<1><<<grid, block, 0, stream>>>(q, selected, invalid, out, count);
    else if (count <= 512) attend<2><<<grid, block, 0, stream>>>(q, selected, invalid, out, count);
    else if (count <= 1024) attend<4><<<grid, block, 0, stream>>>(q, selected, invalid, out, count);
    else attend<8><<<grid, block, 0, stream>>>(q, selected, invalid, out, count);
    return cudaGetLastError();
}
} // namespace cloudsllm::dcp
