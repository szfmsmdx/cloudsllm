#include "cloudsllm/moe.cuh"

#include <cuda_fp4.h>

namespace cloudsllm::moe {
namespace {
constexpr int warps = 4;
using bf16 = __nv_bfloat16;

__device__ __forceinline__ float scale(unsigned e) {
    // E8M0 code 0 represents 2^-127, not zero.
    return __uint_as_float(e ? e << 23 : 0x00400000u);
}

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int d = 16; d; d /= 2)
        value += __shfl_down_sync(0xffffffffu, value, d);
    return value;
}

__device__ constexpr float codes[] = {
    0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6
};

// Independent scalar decode for the timing and numerical control.
template<int K>
__device__ float scalar_dot(const Arguments& a, const bf16* x, std::size_t start) {
    float sum = 0;
    for (int k = threadIdx.x; k < K; k += 32) {
        const unsigned byte = a.packed[(start + k) / 2];
        const unsigned code = (byte >> (4 * (k & 1))) & 15;
        sum = fmaf(__bfloat162float(x[k]), codes[code] * scale(a.scales[(start + k) / 32]), sum);
    }
    return sum;
}

struct alignas(16) Vec8 {
    __nv_bfloat162 pair[4];
};

__device__ __forceinline__ float dot8(const Arguments& a, const Vec8& x, std::size_t start) {
    const auto word = reinterpret_cast<const unsigned*>(a.packed)[start / 8];
    float sum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto byte = static_cast<__nv_fp4x2_storage_t>(word >> (i * 8));
        const __half2 h(__nv_cvt_fp4x2_to_halfraw2(byte, __NV_E2M1));
        const float2 w = __half22float2(h);
        const float2 v = __bfloat1622float2(x.pair[i]);
        sum = fmaf(v.x, w.x, sum);
        sum = fmaf(v.y, w.y, sum);
    }
    return sum * scale(a.scales[start / 32]);
}

// One warp computes a row. W1 and W3 share the same vector load of x.
template<bool Up, bool Vector, int I>
__global__ void project(Arguments a) {
    constexpr int K = Up ? hidden : I;
    constexpr int N = Up ? I : hidden;
    static_assert(K % 256 == 0 && N % warps == 0);
    const int route = a.order ? a.order[blockIdx.y] : int(blockIdx.y);
    if (a.expert_ids[route] < 0) return;
    const int row = blockIdx.x * warps + threadIdx.y;
    const bf16* x = Up ? a.input + (route / topk) * K : a.activated + route * K;
    constexpr std::size_t matrix = hidden * I;
    const std::size_t start = a.expert_ids[route] * (3 * matrix) + (Up ? 0 : matrix) + row * K;
    float first = 0, third = 0;
    if constexpr (Vector) {
#pragma unroll 2
        for (int k = threadIdx.x * 8; k < K; k += 256) {
            const Vec8 v = *reinterpret_cast<const Vec8*>(x + k);
            first += dot8(a, v, start + k);
            if constexpr (Up) third += dot8(a, v, start + 2 * matrix + k);
        }
    } else {
        first = scalar_dot<K>(a, x, start);
        if constexpr (Up) third = scalar_dot<K>(a, x, start + 2 * matrix);
    }
    first = warp_sum(first);
    if constexpr (Up) {
        third = warp_sum(third);
        if (threadIdx.x == 0) {
            const float gate = 4.f * tanhf(first * .25f) / (1.f + expf(-first));
            const float linear = 25.f * tanhf(third / 25.f);
            a.activated[route * N + row] = __float2bfloat16_rn(gate * linear);
        }
    } else if (threadIdx.x == 0) {
        a.projected[route * N + row] = first;
    }
}

// Bucket the local routes entirely on device. Top-k indices are distinct per
// token, so an expert has at most one assignment from each token.
template<class Plan>
__global__ void bucket(Arguments a, int routes, Plan* plan) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= routes) return;
    const int e = a.expert_ids[r];
    if (e >= 0) plan->routes[e][atomicAdd(&plan->counts[e], 1)] = r;
}

__global__ void make_tiles(RoutingPlan* plan, int local) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= local || !plan->counts[e]) return;
    const int count = plan->counts[e], tiles = (count + 7) / 8;
    const int base = atomicAdd(&plan->size, tiles);
    for (int j = 0; j < tiles * 8; ++j)
        plan->tiles[base + j / 8][j % 8] = j < count ? plan->routes[e][j] : -1;
}

constexpr int group_width = 32;
constexpr int groups_per_expert = max_wide_tokens / group_width;
static_assert(max_wide_tokens % group_width == 0);

__global__ void make_wide_tiles(WideRoutingPlan* plan) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= experts / 2 || !plan->counts[e]) return;
    const int groups = (plan->counts[e] + group_width - 1) / group_width;
    const int start = atomicAdd(&plan->size, groups);
    for (int i = 0; i < groups; ++i) plan->tiles[start + i] = e * groups_per_expert + i;
}

__device__ __forceinline__ unsigned mul_bf16(unsigned x, unsigned y) {
    unsigned out;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(x), "r"(y));
    return out;
}

// Four E2M1 nibbles -> two BF16 pairs. Lookup the high and low bytes of
// unsigned magnitudes separately, then inject sign bits and a shared scale.
__device__ __forceinline__ uint2 unpack4(unsigned w, unsigned factor) {
    const unsigned idx = w & 0x7777u;
    const unsigned lo = __byte_perm(0xc0800000u, 0xc0804000u, idx);
    const unsigned hi = __byte_perm(0x3f3f3f00u, 0x40404040u, idx);
    const unsigned ab = __byte_perm(lo, hi, 0x5140) | ((w & 8u) << 12) | ((w & 0x80u) << 24);
    const unsigned cd = __byte_perm(lo, hi, 0x7362) | ((w & 0x800u) << 4) | ((w & 0x8000u) << 16);
    return make_uint2(mul_bf16(ab, factor), mul_bf16(cd, factor));
}

__device__ __forceinline__ uint4 unpack8(const Arguments& a, std::size_t k) {
    const unsigned w = reinterpret_cast<const unsigned*>(a.packed)[k / 8];
    const unsigned e = a.scales[k / 32];
    const unsigned factor = (e ? e << 7 : 0x40u) * 0x10001u;
    const auto p = unpack4(w, factor), q = unpack4(w >> 16, factor);
    return make_uint4(p.x, p.y, q.x, q.y);
}

__device__ __forceinline__ void mma(float4& c, unsigned w0, unsigned w1, unsigned w2,
                                    unsigned w3, unsigned x0, unsigned x1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
        : "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(x0), "r"(x1));
}

template<int K>
__device__ __forceinline__ void tile_dot(float4& c, const Arguments& a, std::size_t k, uint4 x) {
    const uint4 p = unpack8(a, k), q = unpack8(a, k + 8 * K);
    mma(c, p.x, q.x, p.y, q.y, x.x, x.y);
    mma(c, p.z, q.z, p.w, q.w, x.z, x.w);
}

template<bool Up, int I>
__device__ __forceinline__ void store(Arguments a, int route, int row, float gate, float linear) {
    if (route < 0) return;
    if constexpr (Up) {
        float g = 4.f * tanhf(gate * .25f) / (1.f + expf(-gate));
        a.activated[route * I + row] = __float2bfloat16_rn(g * (25.f * tanhf(linear / 25.f)));
    } else {
        a.projected[route * hidden + row] = gate;
    }
}

// Each warp handles 16 output features x 8 assignments sharing one expert.
// Apply the same within-group K permutation to W and x, avoiding a transpose.
template<bool Up, int I>
__global__ void grouped(Arguments a, const RoutingPlan* plan) {
    if (blockIdx.y >= plan->size) return;
    constexpr int K = Up ? hidden : I;
    const int* tile = plan->tiles[blockIdx.y];
    const int lane = threadIdx.x, pair = (lane % 4) * 2;
    const int route = tile[lane / 4], r = route < 0 ? tile[0] : route;
    const int row = (blockIdx.x * warps + threadIdx.y) * 16 + lane / 4;
    const auto* x = Up ? a.input + (r / topk) * K : a.activated + r * K;
    constexpr std::size_t matrix = hidden * I;
    const std::size_t start = a.expert_ids[tile[0]] * (3 * matrix) + (Up ? 0 : matrix) + row * K;
    float4 first{}, third{};
#pragma unroll 2
    for (int k = (lane % 4) * 8; k < K; k += 32) {
        const uint4 v = *reinterpret_cast<const uint4*>(x + k);
        tile_dot<K>(first, a, start + k, v);
        if constexpr (Up) tile_dot<K>(third, a, start + 2 * matrix + k, v);
    }
    const int r0 = tile[pair], r1 = tile[pair + 1];
    store<Up, I>(a, r0, row, first.x, third.x);
    store<Up, I>(a, r1, row, first.y, third.y);
    store<Up, I>(a, r0, row + 8, first.z, third.z);
    store<Up, I>(a, r1, row + 8, first.w, third.w);
}

// X fragments are shared by W1/W3. Each unpacked W fragment feeds up to
// four m16n8k16 pairs before it is discarded. The K order is unchanged.
template<int K, int Tiles>
__device__ __forceinline__ void wide_dot(float4 (&acc)[Tiles], const Arguments& a,
                                         std::size_t k, const uint4 (&x)[Tiles]) {
    const uint4 p = unpack8(a, k), q = unpack8(a, k + 8 * K);
#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
        mma(acc[t], p.x, q.x, p.y, q.y, x[t].x, x[t].y);
        mma(acc[t], p.z, q.z, p.w, q.w, x[t].z, x[t].w);
    }
}

template<bool Up, int Tiles>
__device__ __forceinline__ void wide_rows(const Arguments& a, int expert, const int* routes, int n) {
    constexpr int I = intermediate / 4;
    constexpr int K = Up ? hidden : I;
    constexpr std::size_t matrix = hidden * I;
    const int lane = threadIdx.x, pair = (lane % 4) * 2;
    const int row = (blockIdx.x * warps + threadIdx.y) * 16 + lane / 4;
    const std::size_t start = expert * (3 * matrix) + (Up ? 0 : matrix) + row * K;
    const bf16* inputs[Tiles];
    float4 first[Tiles]{}, third[Tiles]{};
#pragma unroll
    for (int i = 0; i < Tiles; ++i) {
        const int pos = 8 * i + lane / 4;
        const int r = routes[pos < n ? pos : 0];
        inputs[i] = Up ? a.input + (r / topk) * K : a.activated + r * K;
    }
#pragma unroll 2
    for (int k = (lane % 4) * 8; k < K; k += 32) {
        uint4 x[Tiles];
#pragma unroll
        for (int i = 0; i < Tiles; ++i) x[i] = *reinterpret_cast<const uint4*>(inputs[i] + k);
        wide_dot<K>(first, a, start + k, x);
        if constexpr (Up) wide_dot<K>(third, a, start + 2 * matrix + k, x);
    }
#pragma unroll
    for (int i = 0; i < Tiles; ++i) {
        const int pos = 8 * i + pair;
        const int r0 = pos < n ? routes[pos] : -1;
        const int r1 = pos + 1 < n ? routes[pos + 1] : -1;
        store<Up, I>(a, r0, row, first[i].x, third[i].x);
        store<Up, I>(a, r1, row, first[i].y, third[i].y);
        store<Up, I>(a, r0, row + 8, first[i].z, third[i].z);
        store<Up, I>(a, r1, row + 8, first[i].w, third[i].w);
    }
}

template<bool Up>
__global__ void wide(Arguments a, const WideRoutingPlan* plan) {
    if (blockIdx.y >= plan->size) return;
    const int descriptor = plan->tiles[blockIdx.y];
    const int e = descriptor / groups_per_expert;
    const int offset = (descriptor % groups_per_expert) * group_width;
    const int* routes = plan->routes[e] + offset;
    const int n = plan->counts[e] - offset;
    if (n <= 8) wide_rows<Up, 1>(a, e, routes, n);
    else if (n <= 16) wide_rows<Up, 2>(a, e, routes, n);
    else wide_rows<Up, 4>(a, e, routes, n);
}

__global__ void combine(Arguments a) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int token = blockIdx.y;
    float sum = 0;
#pragma unroll
    for (int i = 0; i < topk; ++i) {
        const int route = token * topk + i;
        if (a.expert_ids[route] >= 0)
            sum = fmaf(a.routing[route], a.projected[route * hidden + col], sum);
    }
    a.output[token * hidden + col] = sum;
}

template<bool Vector, int I = intermediate>
cudaError_t launch(Arguments a, int tokens, cudaStream_t stream) {
    if (tokens < 1 || tokens > 48 * 5) return cudaErrorInvalidValue;
    const dim3 block(32, warps);
    project<true, Vector, I><<<dim3(I / warps, tokens * topk), block, 0, stream>>>(a);
    if (auto status = cudaGetLastError(); status != cudaSuccess) return status;
    project<false, Vector, I><<<dim3(hidden / warps, tokens * topk), block, 0, stream>>>(a);
    if (auto status = cudaGetLastError(); status != cudaSuccess) return status;
    combine<<<dim3(hidden / 256, tokens), 256, 0, stream>>>(a);
    return cudaGetLastError();
}
}  // namespace

cudaError_t run(Arguments a, int tokens, cudaStream_t stream) {
    return launch<true>(a, tokens, stream);
}
cudaError_t run_scalar(Arguments a, int tokens, cudaStream_t stream) {
    return launch<false>(a, tokens, stream);
}

cudaError_t run_tp4(Arguments a, int tokens, cudaStream_t stream) {
    return launch<true, intermediate / 4>(a, tokens, stream);
}

template<int I>
cudaError_t launch_grouped(Arguments a, int tokens, int local, RoutingPlan* plan, cudaStream_t stream) {
    if (tokens < 1 || tokens > 240 || local < 1 || local > experts || !plan)
        return cudaErrorInvalidValue;
    auto status = cudaMemsetAsync(plan, 0, offsetof(RoutingPlan, routes), stream);
    if (status != cudaSuccess) return status;
    const int routes = tokens * topk;
    bucket<<<(routes + 127) / 128, 128, 0, stream>>>(a, routes, plan);
    make_tiles<<<(local + 127) / 128, 128, 0, stream>>>(plan, local);
    const int bound = local + routes / 8;
    const int groups = bound < routes ? bound : routes;
    const dim3 block(32, warps);
    grouped<true, I><<<dim3(I / (warps * 16), groups), block, 0, stream>>>(a, plan);
    grouped<false, I><<<dim3(hidden / (warps * 16), groups), block, 0, stream>>>(a, plan);
    combine<<<dim3(hidden / 256, tokens), 256, 0, stream>>>(a);
    return cudaGetLastError();
}

cudaError_t run_grouped(Arguments a, int tokens, int local, RoutingPlan* plan, cudaStream_t stream) {
    return launch_grouped<intermediate>(a, tokens, local, plan, stream);
}
cudaError_t run_grouped_tp4(Arguments a, int tokens, RoutingPlan* plan, cudaStream_t stream) {
    return launch_grouped<intermediate / 4>(a, tokens, experts / 2, plan, stream);
}

cudaError_t run_wide_tp4(Arguments a, int tokens, WideRoutingPlan* plan, cudaStream_t stream) {
    if (tokens < 1 || tokens > max_wide_tokens || !plan) return cudaErrorInvalidValue;
    auto status = cudaMemsetAsync(plan, 0, offsetof(WideRoutingPlan, routes), stream);
    if (status != cudaSuccess) return status;
    const int routes = tokens * topk;
    bucket<<<(routes + 127) / 128, 128, 0, stream>>>(a, routes, plan);
    make_wide_tiles<<<(experts / 2 + 127) / 128, 128, 0, stream>>>(plan);
    const int bound = experts / 2 + routes / group_width;
    const int groups = bound < routes ? bound : routes;
    const dim3 block(32, warps);
    wide<true><<<dim3(intermediate / (4 * warps * 16), groups), block, 0, stream>>>(a, plan);
    wide<false><<<dim3(hidden / (warps * 16), groups), block, 0, stream>>>(a, plan);
    combine<<<dim3(hidden / 256, tokens), 256, 0, stream>>>(a);
    return cudaGetLastError();
}
}  // namespace cloudsllm::moe
