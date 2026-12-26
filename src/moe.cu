#include "cloudsllm/moe.cuh"
#include "cloudsllm/moe_layout.hpp"

#include <cuda_fp4.h>
#include <type_traits>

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

template<int Width, class Plan>
__global__ void make_wide_tiles(Plan* plan) {
    constexpr int groups_per_expert = Plan::capacity / Width;
    static_assert(Plan::capacity % Width == 0);
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= experts / 2 || !plan->counts[e]) return;
    const int groups = (plan->counts[e] + Width - 1) / Width;
    const int start = atomicAdd(&plan->size, groups);
    for (int i = 0; i < groups; ++i) plan->tiles[start + i] = e * groups_per_expert + i;
}

__device__ __forceinline__ unsigned mul_bf16(unsigned x, unsigned y) {
    unsigned out;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(x), "r"(y));
    return out;
}

constexpr int tp_inner = intermediate / 4;
constexpr int blocks_per_matrix = tp_inner * hidden / (16 * 32);

// The physical unit is [16 rows,32 columns]. Lane l reads row l/4 and
// row l/4+8 together. Thirty-two consecutive uint2 values fill the warp.
__global__ void repack(const unsigned* src, const unsigned char* scales,
                       uint2* dst, unsigned short* new_scales) {
    const int matrix = blockIdx.y;
    const int k = matrix % 3 == 1 ? tp_inner : hidden;
    const int tile = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    const int row = tile / (k / 32) * 16 + lane / 4;
    const int column = tile % (k / 32) * 32;
    const std::size_t offset = std::size_t(matrix) * tp_inner * hidden + row * k + column;
    const int block = matrix * blocks_per_matrix + tile;
    const auto p = src[offset / 8 + lane % 4], q = src[offset / 8 + k + lane % 4];
    dst[block * 32 + lane] = make_uint2(layout::encode(p), layout::encode(q));
    if (lane % 4 == 0) {
        new_scales[block * 8 + lane / 4] = scales[offset / 32] |
                                           (unsigned(scales[offset / 32 + k / 4]) << 8);
    }
}

__device__ __forceinline__ uint4 restore(unsigned word, unsigned e) {
    // BF16 values in extract() carry an extra factor of 2^-126.
    // Large group scales need a second multiply to avoid exponent overflow.
    const unsigned f = (e <= 128 ? e + 126 : 253) * 0x00800080u;
    uint4 v = make_uint4(mul_bf16(layout::extract<0>(word), f), mul_bf16(layout::extract<1>(word), f),
                         mul_bf16(layout::extract<2>(word), f), mul_bf16(layout::extract<3>(word), f));
    if (e > 128) {
        const unsigned factor = e * 0x00800080u;
        v = make_uint4(mul_bf16(v.x, factor), mul_bf16(v.y, factor),
                       mul_bf16(v.z, factor), mul_bf16(v.w, factor));
    }
    return v;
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
    if (blockIdx.y >= static_cast<unsigned>(plan->size)) return;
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
template<int K, bool Tiled, int Tiles>
__device__ __forceinline__ void wide_dot(float4 (&acc)[Tiles], const Arguments& a,
                                         std::size_t k, const uint4 (&x)[Tiles]) {
    uint4 p, q;
    if constexpr (Tiled) {
        const uint2 pair = reinterpret_cast<const uint2*>(a.packed)[k * 32 + threadIdx.x];
        const unsigned f = reinterpret_cast<const unsigned short*>(a.scales)[k * 8 + threadIdx.x / 4];
        p = restore(pair.x, f & 255);
        q = restore(pair.y, f >> 8);
    } else {
        p = unpack8(a, k);
        q = unpack8(a, k + 8 * K);
    }
#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
        mma(acc[t], p.x, q.x, p.y, q.y, x[t].x, x[t].y);
        mma(acc[t], p.z, q.z, p.w, q.w, x[t].z, x[t].w);
    }
}

template<bool Up, int Tiles, bool Tiled>
__device__ __forceinline__ void wide_rows(const Arguments& a, int expert, const int* routes, int n) {
    constexpr int I = intermediate / 4;
    constexpr int K = Up ? hidden : I;
    constexpr std::size_t matrix = hidden * I;
    const int lane = threadIdx.x, pair = (lane % 4) * 2;
    const int row = (blockIdx.x * warps + threadIdx.y) * 16 + lane / 4;
    constexpr std::size_t stride = Tiled ? blocks_per_matrix : matrix;
    const std::size_t start = expert * (3 * stride) + (Up ? 0 : stride)
                               + (Tiled ? row / 16 * (K / 32) : row * K);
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
        const auto offset = start + (Tiled ? k / 32 : k);
        wide_dot<K, Tiled>(first, a, offset, x);
        if constexpr (Up) wide_dot<K, Tiled>(third, a, offset + 2 * stride, x);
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

template<bool Up, int Width, bool Tiled>
__global__ void wide(Arguments a, const WideRoutingPlan* plan) {
    if (blockIdx.y >= static_cast<unsigned>(plan->size)) return;
    constexpr int groups_per_expert = max_wide_tokens / Width;
    const int descriptor = plan->tiles[blockIdx.y];
    const int e = descriptor / groups_per_expert;
    const int offset = (descriptor % groups_per_expert) * Width;
    const int* routes = plan->routes[e] + offset;
    const int n = plan->counts[e] - offset;
    if (n <= 8) wide_rows<Up, 1, Tiled>(a, e, routes, n);
    else if (n <= 16) wide_rows<Up, 2, Tiled>(a, e, routes, n);
    else if (Width == 32 || n <= 32) wide_rows<Up, 4, Tiled>(a, e, routes, n);
    else if constexpr (Width == 64) wide_rows<Up, 8, Tiled>(a, e, routes, n);
}

// Four warps share 64 routed input vectors. An asynchronous copy fills the
// next 128-column K panel while the current panel feeds the tensor cores.
struct InputPanel {
    uint4 values[4][8][32];  // K fragments, groups of eight input rows, warp lane
};

__device__ __forceinline__ void stage(InputPanel& panel, const bf16* x0, const bf16* x1) {
    const int lane = threadIdx.x;
#pragma unroll
    for (int f = 0; f < 4; ++f) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            auto dst = __cvta_generic_to_shared(&panel.values[f][threadIdx.y + i * 4][lane]);
            const auto* src = (i ? x1 : x0) + f * 32;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(static_cast<unsigned>(dst)), "l"(src) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

struct Fragment {
    uint4 p, q;
    __device__ __forceinline__ void decode(uint2 w, unsigned short e) {
        p = restore(w.x, e & 255);
        q = restore(w.y, e >> 8);
    }
    __device__ __forceinline__ void load(const Arguments& a, int block) {
        decode(reinterpret_cast<const uint2*>(a.packed)[block * 32 + threadIdx.x],
               reinterpret_cast<const unsigned short*>(a.scales)[block * 8 + threadIdx.x / 4]);
    }
    __device__ __forceinline__ void accum(float4& sum, const uint4& x) const {
        mma(sum, p.x, q.x, p.y, q.y, x.x, x.y);
        mma(sum, p.z, q.z, p.w, q.w, x.z, x.w);
    }
};

template<bool Up>
__device__ __forceinline__ void store_panel(Arguments a, const int* routes, int n, int row,
                                            const float4 (&first)[8], const float4 (&third)[8]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = 8 * i + (threadIdx.x % 4) * 2;
        const int left = col < n ? routes[col] : -1;
        const int right = col + 1 < n ? routes[col + 1] : -1;
        store<Up, tp_inner>(a, left, row, first[i].x, third[i].x);
        store<Up, tp_inner>(a, right, row, first[i].y, third[i].y);
        store<Up, tp_inner>(a, left, row + 8, first[i].z, third[i].z);
        store<Up, tp_inner>(a, right, row + 8, first[i].w, third[i].w);
    }
}

template<bool Up>
__global__ void panel_project(Arguments a, const WideRoutingPlan* plan) {
    if (blockIdx.y >= static_cast<unsigned>(plan->size)) return;
    constexpr int K = Up ? hidden : tp_inner;
    constexpr int groups_per_expert = max_wide_tokens / 64;
    static_assert(K % 128 == 0 && warps == 4);
    const int descriptor = plan->tiles[blockIdx.y];
    const int e = descriptor / groups_per_expert;
    const int offset = (descriptor % groups_per_expert) * 64;
    const int* routes = plan->routes[e] + offset;
    const int n = plan->counts[e] - offset;
    const int lane = threadIdx.x;
    const int row_block = blockIdx.x * warps + threadIdx.y;
    const int row = row_block * 16 + lane / 4;
    const int pos = threadIdx.y * 8 + lane / 4;
    const int r0 = routes[pos < n ? pos : 0];
    const int r1 = routes[pos + 32 < n ? pos + 32 : 0];
    const bf16* x0 = (Up ? a.input + r0 / topk * K : a.activated + r0 * K) + lane % 4 * 8;
    const bf16* x1 = (Up ? a.input + r1 / topk * K : a.activated + r1 * K) + lane % 4 * 8;
    const int base = (e * 3 + (Up ? 0 : 1)) * blocks_per_matrix + row_block * (K / 32);
    __shared__ InputPanel panels[2];
    float4 first[8]{}, third[8]{};
    stage(panels[0], x0, x1);
#pragma unroll 1
    for (int step = 0; step < K / 128; ++step) {
        const int next = (step + 1) * 128;
        if (next < K) {
            stage(panels[(step + 1) & 1], x0 + next, x1 + next);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
#pragma unroll 1
        for (int f = 0; f < 4; ++f) {
            Fragment a1, a3;
            const int block = base + step * 4 + f;
            a1.load(a, block);
            if constexpr (Up) a3.load(a, block + 2 * blocks_per_matrix);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint4 x = panels[step & 1].values[f][i][lane];
                a1.accum(first[i], x);
                if constexpr (Up) a3.accum(third[i], x);
            }
        }
        __syncthreads();
    }
    store_panel<Up>(a, routes, n, row, first, third);
}

// One 64-column stage includes both the input and the compressed matrices.
// A warp copies two adjacent 16x32 weight tiles with one vector per lane.
template<bool Up>
struct Prefetch {
    uint4 x[2][8][32];
    uint2 weights[Up ? 2 : 1][warps][64];
    unsigned short scales[Up ? 2 : 1][warps][16];

    __device__ __forceinline__ static void copy16(void* dst, const void* src) {
        const auto smem = static_cast<unsigned>(__cvta_generic_to_shared(dst));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(smem), "l"(src) : "memory");
    }

    __device__ __forceinline__ void issue(const Arguments& a, int base,
                                           const bf16* x0, const bf16* x1, int step) {
        using namespace layout::panel;
        const int lane = threadIdx.x, warp = threadIdx.y;
#pragma unroll
        for (int f = 0; f < 2; ++f) {
            const int k = step * depth + column(lane, f);
            copy16(&x[f][warp][lane], x0 + k);
            copy16(&x[f][warp + 4][lane], x1 + k);
        }
#pragma unroll
        for (int p = 0; p < (Up ? 2 : 1); ++p) {
            const int block = base + step * 2 + p * 2 * blocks_per_matrix;
            copy16(&weights[p][warp][lane * 2], a.packed + block * 256 + lane * 16);
            if (lane < 2)
                copy16(&scales[p][warp][lane * 8], a.scales + block * 16 + lane * 16);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    __device__ __forceinline__ Fragment fragment(int p, int f) const {
        Fragment result;
        result.decode(weights[p][threadIdx.y][f * 32 + threadIdx.x],
                      scales[p][threadIdx.y][f * 8 + threadIdx.x / 4]);
        return result;
    }
};

template<bool Up>
__global__ void prefill_project(Arguments a, const PrefillRoutingPlan* plan) {
    using namespace layout::panel;
    if (blockIdx.y >= static_cast<unsigned>(plan->size)) return;
    constexpr int K = Up ? hidden : tp_inner;
    constexpr int steps = K / depth, per_expert_tiles = PrefillRoutingPlan::capacity / width;
    static_assert(K % depth == 0 && steps >= 2 && stages == 3 && warps == 4);
    static_assert(stages * sizeof(Prefetch<Up>) <= 48 * 1024);
    const int descriptor = plan->tiles[blockIdx.y];
    const int e = descriptor / per_expert_tiles;
    const int offset = (descriptor % per_expert_tiles) * width;
    const int* routes = plan->routes[e] + offset;
    const int n = plan->counts[e] - offset;
    if (n <= 8) return wide_rows<Up, 1, true>(a, e, routes, n);
    if (n <= 16) return wide_rows<Up, 2, true>(a, e, routes, n);
    if (n <= 32) return wide_rows<Up, 4, true>(a, e, routes, n);

    const int lane = threadIdx.x, warp = threadIdx.y;
    const int row_block = blockIdx.x * warps + warp;
    const int base = (e * 3 + (Up ? 0 : 1)) * blocks_per_matrix + row_block * (K / 32);
    const auto input = [&](int row) {
        const int r = routes[row < n ? row : 0];
        return Up ? a.input + (r / topk) * K : a.activated + r * K;
    };
    const bf16* x0 = input(input_row(warp, lane, 0));
    const bf16* x1 = input(input_row(warp, lane, 1));
    __shared__ Prefetch<Up> ring[stages];
    float4 first[8]{}, third[8]{};
    ring[0].issue(a, base, x0, x1, 0);
    ring[1].issue(a, base, x0, x1, 1);
#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        if (step + 1 < steps) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        // All readers have finished step-1 before step+2 reuses its storage.
        __syncthreads();
        if (step + 2 < steps) ring[buffer(step + 2)].issue(a, base, x0, x1, step + 2);
        const auto& panel = ring[buffer(step)];
#pragma unroll 1
        for (int f = 0; f < 2; ++f) {
            const auto a1 = panel.fragment(0, f);
            Fragment a3;
            if constexpr (Up) a3 = panel.fragment(1, f);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint4 x = panel.x[f][i][lane];
                a1.accum(first[i], x);
                if constexpr (Up) a3.accum(third[i], x);
            }
        }
    }
    store_panel<Up>(a, routes, n, row_block * 16 + lane / 4, first, third);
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

template<int Width, bool Tiled, bool Panel = false, class Plan>
cudaError_t launch_wide(Arguments a, int tokens, Plan* plan, cudaStream_t stream) {
    if (tokens < 1 || tokens > Plan::capacity || !plan) return cudaErrorInvalidValue;
    auto status = cudaMemsetAsync(plan, 0, offsetof(Plan, routes), stream);
    if (status != cudaSuccess) return status;
    const int routes = tokens * topk;
    bucket<<<(routes + 127) / 128, 128, 0, stream>>>(a, routes, plan);
    make_wide_tiles<Width><<<(experts / 2 + 127) / 128, 128, 0, stream>>>(plan);
    const int bound = experts / 2 + routes / Width;
    const int groups = bound < routes ? bound : routes;
    const dim3 block(32, warps);
    const dim3 up_grid(tp_inner / (warps * 16), groups), down_grid(hidden / (warps * 16), groups);
    if constexpr (std::is_same_v<Plan, PrefillRoutingPlan>) {
        static_assert(Width == layout::panel::width && Tiled);
        prefill_project<true><<<up_grid, block, 0, stream>>>(a, plan);
        prefill_project<false><<<down_grid, block, 0, stream>>>(a, plan);
    } else if constexpr (Panel) {
        static_assert(Width == 64 && Tiled);
        panel_project<true><<<up_grid, block, 0, stream>>>(a, plan);
        panel_project<false><<<down_grid, block, 0, stream>>>(a, plan);
    } else {
        wide<true, Width, Tiled><<<up_grid, block, 0, stream>>>(a, plan);
        wide<false, Width, Tiled><<<down_grid, block, 0, stream>>>(a, plan);
    }
    combine<<<dim3(hidden / 256, tokens), 256, 0, stream>>>(a);
    return cudaGetLastError();
}

cudaError_t run_wide_tp4(Arguments a, int tokens, WideRoutingPlan* plan, cudaStream_t stream) {
    return launch_wide<32, false>(a, tokens, plan, stream);
}

cudaError_t prepare_tp4(const std::uint8_t* packed, const std::uint8_t* scales,
                        std::uint8_t* tiled, std::uint8_t* tiled_scales, int count, cudaStream_t stream) {
    if (count < 1 || count > experts / 2 || packed == tiled || scales == tiled_scales)
        return cudaErrorInvalidValue;
    static_assert(blocks_per_matrix % warps == 0);
    const dim3 grid(blocks_per_matrix / warps, count * 3);
    repack<<<grid, dim3(32, warps), 0, stream>>>(reinterpret_cast<const unsigned*>(packed), scales,
        reinterpret_cast<uint2*>(tiled), reinterpret_cast<unsigned short*>(tiled_scales));
    return cudaGetLastError();
}

cudaError_t run_tiled_tp4(Arguments a, int tokens, WideRoutingPlan* plan, cudaStream_t stream) {
    return launch_wide<32, true>(a, tokens, plan, stream);
}

cudaError_t run_panel_tp4(Arguments a, int tokens, WideRoutingPlan* plan, cudaStream_t stream) {
    return launch_wide<64, true, true>(a, tokens, plan, stream);
}
cudaError_t run_prefill_tp4(Arguments a, int tokens, PrefillRoutingPlan* plan, cudaStream_t stream) {
    return launch_wide<layout::panel::width, true>(a, tokens, plan, stream);
}
}  // namespace cloudsllm::moe
