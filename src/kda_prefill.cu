#include "cloudsllm/kda_prefill.cuh"
#include "cloudsllm/kda.hpp"
#include "kda3.hpp"

#include <cstdint>

// Chunk factorization of the same recurrence as kda.cu. For a chunk let D_i
// be the cumulative channel decay through position i. All products and ratios
// involving D act independently on the key dimension. The -5 lower bound
// permits a 16-token chunk without overflowing BF16 exp(80).
//
// X = K * D, Z = Q * D, R = K / D, W = K * D_last / D
// A = strict_lower(X R^T), C = lower(Z R^T), B = diag(beta)
// U = (I + B A)^-1 B
// Delta = U (V - X S), Y = Z S + C Delta, S' = D_last * S + W^T Delta.
// S is written here as [key,value]; persistent storage remains [value,key].
// See https://github.com/MoonshotAI/FlashKDA/blob/master/docs/20260420-flashkda-v1-deep-dive.md
// for the 16-token decomposition. This path additionally partitions columns
// of S to expose much more concurrency when a TP rank owns only 12 heads.
namespace cloudsllm::kda {
namespace {
using bf = __nv_bfloat16;
using idx = std::int64_t;
constexpr int chunk = 16, partitions = dim / chunk;

// MMA operands are prearranged in lane order by the token-parallel pass.
// This lets the recurrent pass load each fragment as a single vector.
struct alignas(16) Tile {
    uint4 q[partitions][32], k[partitions][32], w[partitions][32];
    uint4 u[32], c[32];
    uint2 v[dim / 8][32];
    float decay[dim];
};

__device__ unsigned pack(float a, float b) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(a)) |
           (unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(b))) << 16);
}

__device__ unsigned transpose(unsigned pair) {
    unsigned out;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(out) : "r"(pair));
    return out;
}

__device__ float4 mma(uint4 a, uint2 b, float4 acc) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc.x), "+f"(acc.y), "+f"(acc.z), "+f"(acc.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
    return acc;
}

__device__ float4 residual(float4 acc) {
    return {acc.x - __bfloat162float(__float2bfloat16_rn(acc.x)),
            acc.y - __bfloat162float(__float2bfloat16_rn(acc.y)),
            acc.z - __bfloat162float(__float2bfloat16_rn(acc.z)),
            acc.w - __bfloat162float(__float2bfloat16_rn(acc.w))};
}

__device__ uint2 as_b(float4 acc) {
    return {transpose(pack(acc.x, acc.y)), transpose(pack(acc.z, acc.w))};
}

__device__ float logistic(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }
__device__ float warp_sum(float x) {
    #pragma unroll
    for (int k = 16; k; k >>= 1) x += __shfl_xor_sync(0xffffffffu, x, k);
    return x;
}

__device__ float4 load4(const bf* ptr) {
    const uint2 p = *reinterpret_cast<const uint2*>(ptr);
    return {__bfloat162float(__ushort_as_bfloat16(p.x & 65535)),
            __bfloat162float(__ushort_as_bfloat16(p.x >> 16)),
            __bfloat162float(__ushort_as_bfloat16(p.y & 65535)),
            __bfloat162float(__ushort_as_bfloat16(p.y >> 16))};
}

template<bool Packed>
__device__ bf raw(const Arguments& a, int b, int slot, int p, int t, int channel) {
    const int size = a.heads * dim;
    if (t < 0) return a.history[((idx(slot) * 3 + p) * 3 + t + 3) * size + channel];
    return (p == 0 ? a.q : p == 1 ? a.k : a.v)[(idx(b) * a.steps + t) * (Packed ? joint_pitch : size) + channel];
}

template<int Stride>
__device__ uint4 fragment(const float (&x)[chunk][Stride], int col, int lane) {
    const int row = lane / 4, j = col + lane % 4 * 2;
    return {pack(x[row][j], x[row][j + 1]), pack(x[row + 8][j], x[row + 8][j + 1]),
            pack(x[row][j + 8], x[row][j + 9]), pack(x[row + 8][j + 8], x[row + 8][j + 9])};
}

template<int Stride>
struct Scratch {
    union { float q[chunk][Stride]; float4 qk[8][2][32]; };
    union { float v[chunk][Stride]; float4 kk[8][2][32]; };
    float k[chunk][Stride], g[chunk][Stride];
    float beta[chunk];
    float a[chunk][chunk], c[chunk][chunk];
};

// Read adjacent pairs in MMA lane order. Eight padding floats per row
// place the four rows of each half-warp on distinct shared-memory banks.
// Form the Q, K, W and inverse-K fragments from the same loads instead of
// writing scaled Q, K, W back to scratch and reading the fragments again.
template<int Stride>
__device__ void scaled_fragments(const Scratch<Stride>& s, Tile& tile,
                                 uint4& q, uint4& k, uint2 (&keys)[2],
                                 int warp, int lane) {
    unsigned fq[4], fk[4], fw[4], fr[4];
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int col = warp * chunk + (lane % 4) * 2 + half * 8;
        const auto last = *reinterpret_cast<const float2*>(&s.g[chunk - 1][col]);
        #pragma unroll
        for (int side = 0; side < 2; ++side) {
            const int row = lane / 4 + 8 * side, j = half * 2 + side;
            const auto a = *reinterpret_cast<const float2*>(&s.q[row][col]);
            const auto b = *reinterpret_cast<const float2*>(&s.k[row][col]);
            const auto g = *reinterpret_cast<const float2*>(&s.g[row][col]);
            const float dx = __expf(g.x), dy = __expf(g.y);
            const float ix = __expf(-g.x), iy = __expf(-g.y);
            const float kx = b.x * dx, ky = b.y * dy;
            fq[j] = pack(a.x * dx, a.y * dy);
            fk[j] = pack(kx, ky);
            fw[j] = pack(b.x * __expf(last.x - g.x), b.y * __expf(last.y - g.y));
            // Retain both multiplications and their order from the original path.
            fr[j] = pack((kx * ix) * ix, (ky * iy) * iy);
        }
    }
    q = {fq[0], fq[1], fq[2], fq[3]};
    k = {fk[0], fk[1], fk[2], fk[3]};
    keys[0] = {fr[0], fr[2]};
    keys[1] = {fr[1], fr[3]};
    tile.q[warp][lane] = q;
    tile.k[warp][lane] = k;
    tile.w[warp][lane] = {transpose(fw[0]), transpose(fw[2]), transpose(fw[1]), transpose(fw[3])};
}

template<bool Packed>
__global__ void prepare(Arguments a, Tile* tiles, int nchunks) {
    __shared__ Scratch<Packed ? dim + 8 : dim> s;
    const int id = blockIdx.x / nchunks, start = blockIdx.x % nchunks * chunk;
    const int b = id / a.heads, h = id % a.heads;
    const int slot = a.slots ? a.slots[b] : b;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    auto& tile = tiles[blockIdx.x];
    // Each lane computes two adjacent positions and four contiguous
    // channels. Five projection loads cover both 4-tap convolutions.
    const int t0 = warp * 2, channel = h * dim + lane * 4;
    const int size = a.heads * dim;
    #pragma unroll
    for (int p = 0; p < 3; ++p) {
        float4 coeff[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            coeff[j] = reinterpret_cast<const float4*>(a.conv)[p * size + channel + j];
        const bf* src = p == 0 ? a.q : p == 1 ? a.k : a.v;
        float x[2][4] = {};
        #pragma unroll
        for (int r = 0; r < 5; ++r) {
            int t = start + t0 + r - 3;
            float4 value{};
            if (t < 0)
                value = load4(a.history + ((idx(slot) * 3 + p) * 3 + t + 3) * size + channel);
            else if (t < a.steps)
                value = load4(src + (idx(b) * a.steps + t) * (Packed ? joint_pitch : size) + channel);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float z = reinterpret_cast<float*>(&value)[j];
                const float* tap = reinterpret_cast<const float*>(coeff + j);
                if (r < 4) x[0][j] = fmaf(z, tap[r], x[0][j]);
                if (r > 0) x[1][j] = fmaf(z, tap[r - 1], x[1][j]);
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float norm = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v = x[r][j];
                v = __bfloat162float(__float2bfloat16_rn(v * logistic(v)));
                x[r][j] = start + t0 + r < a.steps ? v : 0;
                norm = fmaf(v, v, norm);
            }
            const float scale = p == 2 ? 1.f : rsqrtf(warp_sum(norm) + l2_eps)
                                            * (p == 0 ? rsqrtf(float(dim)) : 1.f);
            float* dst = p == 0 ? s.q[t0 + r] : p == 1 ? s.k[t0 + r] : s.v[t0 + r];
            reinterpret_cast<float4*>(dst)[lane] = {x[r][0] * scale, x[r][1] * scale,
                                                    x[r][2] * scale, x[r][3] * scale};
        }
    }
    const auto bias = reinterpret_cast<const float4*>(a.dt_bias + channel)[0];
    const float rate = __expf(a.a_log[h]);
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int t = t0 + r;
        auto token = (idx(b) * a.steps + start + t) * a.heads + h;
        float4 g{};
        bool valid = start + t < a.steps;
        if (valid) {
            auto logits = load4(a.f + token * dim + lane * 4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float z = reinterpret_cast<float*>(&logits)[j] + reinterpret_cast<const float*>(&bias)[j];
                reinterpret_cast<float*>(&g)[j] = gate_lower_bound * logistic(rate * z);
            }
        }
        reinterpret_cast<float4*>(s.g[t])[lane] = g;
        if (!lane) {
            const idx j = Packed ? (idx(b) * a.steps + start + t) * joint_pitch + h : token;
            s.beta[t] = valid ? logistic(__bfloat162float(a.b[j])) : 0;
        }
    }
    __syncthreads();
    // V is stored in the accumulator layout for the [16,8] V - X S tile.
    #pragma unroll
    for (int tile_v = warp; tile_v < dim / 8; tile_v += 8) {
        const int row = lane / 4, col = tile_v * 8 + (lane % 4) * 2;
        tile.v[tile_v][lane] = {pack(s.v[row][col], s.v[row][col + 1]),
                                pack(s.v[row + 8][col], s.v[row + 8][col + 1])};
    }
    if (tid < dim) {
        float sum = 0;
        #pragma unroll
        for (int t = 0; t < chunk; ++t) {
            sum += s.g[t][tid];
            s.g[t][tid] = sum;
        }
        tile.decay[tid] = __expf(sum);
    }
    __syncthreads();
    const int col = warp * chunk;
    uint4 q, k;
    uint2 keys[2];
    if constexpr (Packed) {
        scaled_fragments(s, tile, q, k, keys, warp, lane);
    } else {
        // Reuse the V array for W now that every V fragment is stored.
        #pragma unroll
        for (int t = tid / dim; t < chunk; t += 2) {
            const int i = tid % dim;
            const float g = s.g[t][i], k = s.k[t][i];
            s.q[t][i] *= __expf(g);
            s.k[t][i] = k * __expf(g);
            s.v[t][i] = k * __expf(s.g[chunk - 1][i] - g);
        }
        __syncthreads();
        q = fragment(s.q, col, lane);
        k = fragment(s.k, col, lane);
        tile.q[warp][lane] = q;
        tile.k[warp][lane] = k;
        auto wt = fragment(s.v, col, lane);
        tile.w[warp][lane] = {transpose(wt.x), transpose(wt.z), transpose(wt.y), transpose(wt.w)};
    }
    __syncthreads();  // Reuse q and v scratch for the per-warp QK/KK partials.
    // K/D = W / D_last would divide tiny BF16 values. Instead form it
    // directly from the FP32 K*D, keeping the two multiplications separate.
    #pragma unroll
    for (int side = 0; side < 2; ++side) {
        uint2 key;
        if constexpr (Packed) {
            key = keys[side];
        } else {
            const int t = lane / 4 + 8 * side, i = col + (lane % 4) * 2;
            float r[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int v = i + (j / 2) * 8 + j % 2;
                float inv = __expf(-s.g[t][v]);
                r[j] = (s.k[t][v] * inv) * inv;
            }
            key = {pack(r[0], r[1]), pack(r[2], r[3])};
        }
        s.qk[warp][side][lane] = mma(q, key, {});
        s.kk[warp][side][lane] = mma(k, key, {});
    }
    __syncthreads();
    const int i = tid / 16, j = tid % 16;
    const int pos = (i % 8) * 4 + (j % 8) / 2;
    const int index = (i / 8) * 2 + j % 2;
    float qk = 0, kk = 0;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        qk += reinterpret_cast<const float*>(&s.qk[r][j / 8][pos])[index];
        kk += reinterpret_cast<const float*>(&s.kk[r][j / 8][pos])[index];
    }
    s.a[i][j] = i > j ? kk * s.beta[i] : 0;
    s.c[i][j] = i >= j ? qk : 0;
    __syncthreads();
    // Invert one row per half warp by right substitution.
    float inverse = i == j ? 1.f : 0.f;
    #pragma unroll
    for (int pivot = chunk - 1; pivot > 0; --pivot)
        inverse -= __shfl_sync(0xffffffffu, inverse, pivot, chunk) * s.a[pivot][j];
    __syncthreads();
    s.a[i][j] = inverse * s.beta[j];
    __syncthreads();
    if (!warp) {
        tile.u[lane] = fragment(s.a, 0, lane);
        tile.c[lane] = fragment(s.c, 0, lane);
    }
}

__device__ float4 plus(float4 a, float4 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
}

__device__ float4 unpack(uint2 x, float4 subtract) {
    return {__bfloat162float(__ushort_as_bfloat16(x.x & 65535)) - subtract.x,
            __bfloat162float(__ushort_as_bfloat16(x.x >> 16)) - subtract.y,
            __bfloat162float(__ushort_as_bfloat16(x.y & 65535)) - subtract.z,
            __bfloat162float(__ushort_as_bfloat16(x.y >> 16)) - subtract.w};
}

// Fetch the next three tiles into registers while computing the current recurrence.
// The physical state spans eight K tiles and one V tile per CTA.
struct Fragment {
    uint4 q[2], k[2], w[2], u, c;
    uint2 v;
    float2 d[2];

    __device__ void load(const Tile& tile, int vtile, int warp, int lane) {
        u = tile.u[lane];
        if (!warp) c = tile.c[lane];
        v = tile.v[vtile][lane];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int r = warp + j * 4;
            w[j] = tile.w[r][lane];
            k[j] = tile.k[r][lane];
            q[j] = tile.q[r][lane];
            d[j] = {tile.decay[r * chunk + lane / 4], tile.decay[r * chunk + lane / 4 + 8]};
        }
    }
};

// One CTA owns 8 value channels. Each warp holds two 16x8 fragments of
// persistent FP32 state and cooperates in reducing the products over K.
__global__ void propagate(Arguments a, const Tile* __restrict__ tiles, int nchunks) {
    const int vtile = blockIdx.x % (dim / 8), id = blockIdx.x / (dim / 8);
    const int b = id / a.heads, h = id % a.heads;
    const int slot = a.slots ? a.slots[b] : b;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int col = vtile * 8 + lane % 4 * 2, row = lane / 4;
    float* state = a.state + (idx(slot) * a.heads + h) * dim * dim + col * dim + row;
    __shared__ float4 partial[2][2][4][32];
    Fragment next{}, future{}, distant{};
    const Tile* sequence = tiles + id * nchunks;
    next.load(sequence[0], vtile, warp, lane);
    future.load(sequence[min(1, nchunks - 1)], vtile, warp, lane);
    distant.load(sequence[min(2, nchunks - 1)], vtile, warp, lane);
    float4 s[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        float* p = state + (warp + j * 4) * chunk;
        s[j] = {p[0], p[dim], p[8], p[dim + 8]};
    }
    for (int c = 0; c < nchunks; ++c) {
        const auto tile = next;
        next = future;
        future = distant;
        distant.load(sequence[min(c + 3, nchunks - 1)], vtile, warp, lane);
        float4 x{}, z{};
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint2 source = as_b(s[j]);
            x = mma(tile.k[j], source, x);
            z = mma(tile.q[j], source, z);
            const float d0 = tile.d[j].x, d1 = tile.d[j].y;
            s[j] = {s[j].x * d0, s[j].y * d0, s[j].z * d1, s[j].w * d1};
        }
        // Alternate buffers. The barrier at c+1 already protects c's reads
        // from being overwritten on iteration c+2.
        auto& partial_k = partial[c & 1][0];
        auto& partial_q = partial[c & 1][1];
        partial_k[warp][lane] = x;
        partial_q[warp][lane] = z;
        __syncthreads();
        x = plus(plus(partial_k[0][lane], partial_k[1][lane]),
                 plus(partial_k[2][lane], partial_k[3][lane]));
        // Carry the residual of each BF16 cast in a second MMA. This
        // bounds the effect of rounding on the persistent FP32 state.
        const float4 error = unpack(tile.v, x);
        const float4 correction = mma(tile.u, as_b(residual(error)), {});
        const float4 change = mma(tile.u, as_b(error), correction);
        const uint2 delta = as_b(change), low = as_b(residual(change));
        if (warp == 0) {
            z = plus(plus(partial_q[0][lane], partial_q[1][lane]),
                     plus(partial_q[2][lane], partial_q[3][lane]));
            float4 y = mma(tile.c, low, mma(tile.c, delta, z));
            const int t = c * chunk + row;
            if (t < a.steps) {
                auto off = ((idx(b) * a.steps + t) * a.heads + h) * dim + col;
                *reinterpret_cast<unsigned*>(a.output + off) = pack(y.x, y.y);
            }
            if (t + 8 < a.steps) {
                auto off = ((idx(b) * a.steps + t + 8) * a.heads + h) * dim + col;
                *reinterpret_cast<unsigned*>(a.output + off) = pack(y.z, y.w);
            }
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) s[j] = mma(tile.w[j], low, mma(tile.w[j], delta, s[j]));
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        float* p = state + (warp + j * 4) * chunk;
        p[0] = s[j].x;
        p[dim] = s[j].y;
        p[8] = s[j].z;
        p[dim + 8] = s[j].w;
    }
}

template<bool Packed>
__global__ void finish(Arguments a) {
    const int id = blockIdx.x * 4 + threadIdx.x / 32;
    if (id >= a.batch * a.steps * a.heads) return;
    const int lane = threadIdx.x % 32;
    auto offset = idx(id) * dim + lane * 4;
    float4 y = load4(a.output + offset);
    const idx extra = Packed ? idx(id / a.heads) * (joint_pitch - a.heads * dim) : 0;
    float4 g = load4(a.g + offset + extra);
    const auto w = reinterpret_cast<const float4*>(a.norm)[lane];
    float sum = y.x * y.x + y.y * y.y + y.z * y.z + y.w * y.w;
    const float inv = rsqrtf(warp_sum(sum) / dim + rms_eps);
    reinterpret_cast<uint2*>(a.output + offset)[0] = {
        pack(y.x * inv * w.x * logistic(g.x), y.y * inv * w.y * logistic(g.y)),
        pack(y.z * inv * w.z * logistic(g.z), y.w * inv * w.w * logistic(g.w))};
    if (id >= a.batch * a.heads) return;
    const int h = id % a.heads, b = id / a.heads;
    const int slot = a.slots ? a.slots[b] : b;
    for (int i = lane; i < 3 * dim; i += 32) {
        const int part = i / dim, channel = h * dim + i % dim;
        const idx base = (idx(slot) * 3 + part) * 3;
        #pragma unroll
        for (int j = 0; j < 3; ++j)
            a.history[(base + j) * a.heads * dim + channel] =
                raw<Packed>(a, b, slot, part, a.steps + j - 3, channel);
    }
}
}  // namespace

extern "C" std::size_t cloudsllm_kda_workspace(int batch, int steps, int heads) {
    if (batch < 1 || batch > 48 || steps < 1 || steps > 16384 ||
        heads < 1 || heads > global_heads) return 0;
    return std::size_t(batch) * ((steps + chunk - 1) / chunk) * heads * sizeof(Tile);
}

template<bool Packed>
static cudaError_t run_prefill(Arguments a, void* workspace, std::size_t bytes, cudaStream_t stream) {
    auto required = cloudsllm_kda_workspace(a.batch, a.steps, a.heads);
    if (!required || !workspace || (reinterpret_cast<std::uintptr_t>(workspace) & 15) ||
        bytes < required || a.journal || !a.q || !a.k || !a.v || !a.f || !a.g || !a.b ||
        !a.conv || !a.a_log || !a.dt_bias || !a.norm || !a.state || !a.history || !a.output)
        return cudaErrorInvalidValue;
    const auto address = [](const void* ptr) { return reinterpret_cast<std::uintptr_t>(ptr); };
    if (((address(a.conv) | address(a.dt_bias) | address(a.norm)) & 15) ||
        ((address(a.q) | address(a.k) | address(a.v) | address(a.f) | address(a.g) |
          address(a.history) | address(a.output)) & 7)) return cudaErrorInvalidValue;
    if constexpr (Packed) {
        const std::size_t field = a.heads * dim * sizeof(bf);
        if (!joint_shape(a.batch, a.steps, a.heads) ||
            address(a.b) != address(a.q) + 6272 * sizeof(bf) ||
            address(a.k) != address(a.q) + field || address(a.v) != address(a.q) + field * 2 ||
            address(a.g) != address(a.q) + field * 3) return cudaErrorInvalidValue;
    }
    auto* tiles = reinterpret_cast<Tile*>(workspace);
    const int chunks = (a.steps + chunk - 1) / chunk;
    prepare<Packed><<<a.batch * a.heads * chunks, 256, 0, stream>>>(a, tiles, chunks);
    auto err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    propagate<<<a.batch * a.heads * (dim / 8), 128, 0, stream>>>(a, tiles, chunks);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    finish<Packed><<<(a.batch * a.steps * a.heads + 3) / 4, 128, 0, stream>>>(a);
    return cudaGetLastError();
}

extern "C" cudaError_t cloudsllm_kda_prefill(Arguments a, void* workspace,
                                            std::size_t bytes, cudaStream_t stream) {
    return run_prefill<false>(a, workspace, bytes, stream);
}

extern "C" cudaError_t cloudsllm_kda_joint(Arguments a, void* workspace,
                                           std::size_t bytes, cudaStream_t stream) {
    return run_prefill<true>(a, workspace, bytes, stream);
}
}  // namespace cloudsllm::kda
