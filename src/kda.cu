#include "cloudsllm/kda.cuh"
#include "cloudsllm/kda_opt.hpp"

#include <cstdint>

namespace cloudsllm::kda {
namespace {
using bf = __nv_bfloat16;
using offset_t = std::int64_t;
constexpr int warps = 16;
constexpr int rows = dim / warps;
constexpr int width = dim / 32;

__device__ float logistic(float x) { return 1.f / (1.f + expf(-x)); }
__device__ float rounded(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ float warp_sum(float x) {
    #pragma unroll
    for (int i = 16; i; i >>= 1) x += __shfl_xor_sync(0xffffffffu, x, i);
    return x;
}

__device__ float inv_norm(const float* partial, float eps) {
    return rsqrtf(((partial[0] + partial[1]) + (partial[2] + partial[3])) + eps);
}

// The history contains raw projections. Negative time addresses the last
// three committed tokens, including when the accepted prefix has length 1.
__device__ bf read_raw(const Arguments& a, int batch, int part, int t, int channel) {
    const int size = a.heads * dim;
    if (t < 0) {
        const int slot = a.slots ? a.slots[batch] : batch;
        return a.history[((offset_t(slot) * 3 + part) * 3 + t + 3) * size + channel];
    }
    const bf* raw = part == 0 ? a.q : part == 1 ? a.k : a.v;
    return raw[(offset_t(batch) * a.steps + t) * size + channel];
}

__device__ void advance_history(const Arguments& a, int batch, int head, int steps, int tid) {
    // One thread per channel; ascending order handles overlapping moves.
    if (tid >= 3 * dim) return;
    const int part = tid / dim;
    const int channel = head * dim + tid % dim;
    const int slot = a.slots ? a.slots[batch] : batch;
    const auto base = (offset_t(slot) * 3 + part) * 3;
    #pragma unroll
    for (int i = 0; i < 3; ++i)
        a.history[(base + i) * a.heads * dim + channel] =
            read_raw(a, batch, part, steps + i - 3, channel);
}

template<bool Verify>
__global__ void recurrent(Arguments a) {
    const int id = blockIdx.x, head = id % a.heads, batch = id / a.heads;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int slot = a.slots ? a.slots[batch] : batch;
    float* base = a.state + (offset_t(slot) * a.heads + head) * dim * dim;
    __shared__ float vectors[3][dim], decay[dim], out[dim], sums[3][4], beta;
    float state[rows][width];
    #pragma unroll
    for (int r = 0; r < rows; ++r) {
        #pragma unroll
        for (int j = 0; j < width; ++j)
            state[r][j] = base[(r * warps + warp) * dim + lane + j * 32];
    }
    for (int t = 0; t < a.steps; ++t) {
        const auto index = (offset_t(batch) * a.steps + t) * a.heads + head;
        if (tid < 3 * dim) {
            const int part = tid / dim, i = tid % dim;
            const int channel = head * dim + i;
            const float* taps = a.conv + (part * a.heads * dim + channel) * 4;
            float z = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                z = fmaf(__bfloat162float(read_raw(a, batch, part, t + j - 3, channel)), taps[j], z);
            z = rounded(z * logistic(z));
            vectors[part][i] = z;
            if (part < 2) {
                const float sum = warp_sum(z * z);
                if (lane == 0) sums[part][i / 32] = sum;
            }
        } else {
            const int i = tid - 3 * dim;
            const float f = __bfloat162float(a.f[index * dim + i]) + a.dt_bias[head * dim + i];
            decay[i] = expf(gate_lower_bound * logistic(expf(a.a_log[head]) * f));
            if (i == 0) beta = logistic(__bfloat162float(a.b[index]));
        }
        __syncthreads();
        const float qs = inv_norm(sums[0], l2_eps) * rsqrtf(float(dim));
        const float ks = inv_norm(sums[1], l2_eps);
        float q[width], k[width], d[width];
        #pragma unroll
        for (int j = 0; j < width; ++j) {
            const int col = lane + j * 32;
            q[j] = vectors[0][col] * qs;
            k[j] = vectors[1][col] * ks;
            d[j] = decay[col];
            if (Verify && warp == 0) {
                a.journal[(index * 3) * dim + col] = d[j];
                a.journal[(index * 3 + 1) * dim + col] = k[j];
            }
        }
        #pragma unroll
        for (int r = 0; r < rows; ++r) {
            const int row = r * warps + warp;
            float prediction = 0;
            #pragma unroll
            for (int j = 0; j < width; ++j) {
                state[r][j] = __fmul_rn(state[r][j], d[j]);
                prediction = fmaf(state[r][j], k[j], prediction);
            }
            const float update = beta * (vectors[2][row] - warp_sum(prediction));
            if (Verify && lane == 0) a.journal[(index * 3 + 2) * dim + row] = update;
            float value = 0;
            #pragma unroll
            for (int j = 0; j < width; ++j) {
                state[r][j] = fmaf(update, k[j], state[r][j]);
                value = fmaf(state[r][j], q[j], value);
            }
            value = warp_sum(value);
            if (lane == 0) out[row] = rounded(value);
        }
        __syncthreads();
        if (tid < dim) {
            const float sum = warp_sum(out[tid] * out[tid]);
            if (lane == 0) sums[2][warp] = sum / dim;
        }
        __syncthreads();
        if (tid < dim) {
            const auto off = index * dim + tid;
            const float value = out[tid] * inv_norm(sums[2], rms_eps) * a.norm[tid];
            a.output[off] = __float2bfloat16_rn(value * logistic(__bfloat162float(a.g[off])));
        }
        __syncthreads();
    }
    if (!Verify) {
        #pragma unroll
        for (int r = 0; r < rows; ++r) {
            #pragma unroll
            for (int j = 0; j < width; ++j)
                base[(r * warps + warp) * dim + lane + j * 32] = state[r][j];
        }
        advance_history(a, batch, head, a.steps, threadIdx.x);
    }
}

__global__ void replay(Arguments a, const int* keep, int* invalid) {
    const int id = blockIdx.x, head = id % a.heads, batch = id / a.heads;
    const int n = keep[batch];
    if (n < 0 || n > a.steps) {
        if (threadIdx.x == 0) atomicExch(invalid, 1);
        return;
    }
    if (!n) return;
    const auto start = (offset_t(batch) * a.steps * a.heads + head) * (3 * dim);
    const int slot = a.slots ? a.slots[batch] : batch;
    float* base = a.state + (offset_t(slot) * a.heads + head) * dim * dim;
    for (int i = threadIdx.x; i < dim * dim; i += blockDim.x) {
        const int row = i / dim, col = i % dim;
        float state = base[i];
        for (int t = 0; t < n; ++t) {
            const float* journal = a.journal + start + t * a.heads * 3 * dim;
            state = fmaf(journal[2 * dim + row], journal[dim + col], __fmul_rn(state, journal[col]));
        }
        base[i] = state;
    }
    advance_history(a, batch, head, n, threadIdx.x);
}

// Same arithmetic and lane ownership as recurrent<true>. Raw inputs and
// forget logits don't depend on the evolving state. Compute the five sets
// of vectors together, then keep all cross-step dependencies in registers.
// Delay RMSNorm until every row is available. Three CTA barriers in total.
__global__ __launch_bounds__(warps * 32) void verify5(Arguments a) {
    constexpr int steps = verify_width;
    const int id = blockIdx.x, head = id % local_heads, batch = id / local_heads;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int slot = a.slots ? a.slots[batch] : batch;
    const auto* base = a.state + (offset_t(slot) * local_heads + head) * dim * dim;
    const int start = batch * steps * local_heads + head;
    __shared__ float vec[3][steps][dim], decay[steps][dim], beta[steps];
    __shared__ float sums[3][steps][4], out[steps][dim], updates[steps][dim];
    if (tid < 3 * dim) {
        const int part = tid / dim, i = tid % dim, channel = head * dim + i;
        const auto* taps = a.conv + (part * local_heads * dim + channel) * 4;
        float raw[steps + 3];
        #pragma unroll
        for (int j = 0; j < steps + 3; ++j)
            raw[j] = __bfloat162float(read_raw(a, batch, part, j - 3, channel));
        #pragma unroll
        for (int t = 0; t < steps; ++t) {
            float z = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) z = fmaf(raw[t + j], taps[j], z);
            z = rounded(z * logistic(z));
            vec[part][t][i] = z;
            if (part < 2) {
                const float sum = warp_sum(z * z);
                if (!lane) sums[part][t][i / 32] = sum;
            }
        }
    } else {
        const int i = tid - 3 * dim;
        const float rate = expf(a.a_log[head]);
        #pragma unroll
        for (int t = 0; t < steps; ++t) {
            const int index = start + t * local_heads;
            const float f = __bfloat162float(a.f[index * dim + i]) + a.dt_bias[head * dim + i];
            decay[t][i] = expf(gate_lower_bound * logistic(rate * f));
            if (!i) beta[t] = logistic(__bfloat162float(a.b[index]));
        }
    }
    float state[rows][width];
    #pragma unroll
    for (int r = 0; r < rows; ++r) {
        #pragma unroll
        for (int j = 0; j < width; ++j)
            state[r][j] = base[(r * warps + warp) * dim + lane + j * 32];
    }
    __syncthreads();
    #pragma unroll 1
    for (int t = 0; t < steps; ++t) {
        const int index = start + t * local_heads;
        const float qs = inv_norm(sums[0][t], l2_eps) * rsqrtf(float(dim));
        const float ks = inv_norm(sums[1][t], l2_eps);
        float q[width], k[width], d[width];
        #pragma unroll
        for (int j = 0; j < width; ++j) {
            const int col = lane + j * 32;
            q[j] = vec[0][t][col] * qs;
            k[j] = vec[1][t][col] * ks;
            d[j] = decay[t][col];
            if (!warp) {
                a.journal[(index * 3) * dim + col] = d[j];
                a.journal[(index * 3 + 1) * dim + col] = k[j];
            }
        }
        #pragma unroll
        for (int r = 0; r < rows; ++r) {
            const int row = r * warps + warp;
            float prediction = 0;
            #pragma unroll
            for (int j = 0; j < width; ++j) {
                state[r][j] = __fmul_rn(state[r][j], d[j]);
                prediction = fmaf(state[r][j], k[j], prediction);
            }
            const float update = beta[t] * (vec[2][t][row] - warp_sum(prediction));
            float value = 0;
            #pragma unroll
            for (int j = 0; j < width; ++j) {
                state[r][j] = fmaf(update, k[j], state[r][j]);
                value = fmaf(state[r][j], q[j], value);
            }
            value = warp_sum(value);
            if (!lane) {
                out[t][row] = rounded(value);
                updates[t][row] = update;
            }
        }
    }
    __syncthreads();
    for (int j = tid; j < steps * dim; j += warps * 32) {
        const int t = j / dim, i = j % dim;
        const float sum = warp_sum(out[t][i] * out[t][i]);
        if (!lane) sums[2][t][i / 32] = sum / dim;
        a.journal[((start + t * local_heads) * 3 + 2) * dim + i] = updates[t][i];
    }
    __syncthreads();
    for (int j = tid; j < steps * dim; j += warps * 32) {
        const int t = j / dim, i = j % dim;
        const int off = (start + t * local_heads) * dim + i;
        const float value = out[t][i] * inv_norm(sums[2][t], rms_eps) * a.norm[i];
        a.output[off] = __float2bfloat16_rn(value * logistic(__bfloat162float(a.g[off])));
    }
}

// Four CTAs/head. Each warp updates eight rows; all eight rows reuse the
// same four key and decay components. Keep the explicit FP32 rounding
// boundary between decay and rank-one update, including in CUDA graphs.
__global__ void replay4(Arguments a, const int* keep, int* invalid) {
    const int id = blockIdx.x / 4, tile = blockIdx.x % 4;
    const int head = id % local_heads, batch = id / local_heads;
    const int n = keep[batch];
    if (n < 0 || n > verify_width) {
        if (!threadIdx.x && !tile && !head) atomicExch(invalid, 1);
        return;
    }
    if (!n) return;
    const int slot = a.slots ? a.slots[batch] : batch;
    const int lane = threadIdx.x % 32, row = (tile * 4 + threadIdx.x / 32) * 8;
    auto* base = reinterpret_cast<float4*>(a.state + (offset_t(slot) * local_heads + head)
                                          * dim * dim + row * dim) + lane;
    float4 state[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) state[r] = base[r * 32];
    #pragma unroll 1
    for (int t = 0; t < n; ++t) {
        const int index = (batch * verify_width + t) * local_heads + head;
        const auto* j = reinterpret_cast<const float4*>(a.journal + index * 3 * dim);
        const auto d = j[lane], k = j[32 + lane];
        #pragma unroll
        for (int group = 0; group < 2; ++group) {
            const auto u = j[64 + row / 4 + group];
            const float update[] = {u.x, u.y, u.z, u.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                auto& s = state[group * 4 + i];
                s.x = fmaf(update[i], k.x, __fmul_rn(s.x, d.x));
                s.y = fmaf(update[i], k.y, __fmul_rn(s.y, d.y));
                s.z = fmaf(update[i], k.z, __fmul_rn(s.z, d.z));
                s.w = fmaf(update[i], k.w, __fmul_rn(s.w, d.w));
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) base[r * 32] = state[r];
    // Each of the first three CTAs owns one projection's history. No CTA
    // reads other projections, even for an accepted prefix shorter than 3.
    advance_history(a, batch, head, n, tile * dim + threadIdx.x);
}

bool valid(const Arguments& a) {
    return a.steps > 0 && a.steps <= (1 << 20) && a.heads > 0 && a.heads <= global_heads &&
           a.batch > 0 && a.batch <= 65535 && a.q && a.k && a.v && a.state && a.history;
}
}  // namespace

extern "C" cudaError_t cloudsllm_kda_forward(Arguments a, cudaStream_t stream) {
    if (!valid(a) || !a.b || !a.f || !a.g || !a.conv || !a.a_log || !a.dt_bias ||
        !a.norm || !a.output || (a.journal && a.steps > verify_width)) return cudaErrorInvalidValue;
    const int blocks = a.batch * a.heads;
    if (a.journal) recurrent<true><<<blocks, warps * 32, 0, stream>>>(a);
    else recurrent<false><<<blocks, warps * 32, 0, stream>>>(a);
    return cudaGetLastError();
}

extern "C" cudaError_t cloudsllm_kda_commit(Arguments a, const int* keep, int* invalid,
                                           cudaStream_t stream) {
    if (!valid(a) || !a.journal || a.steps > verify_width || !keep || !invalid)
        return cudaErrorInvalidValue;
    replay<<<a.batch * a.heads, warps * 32, 0, stream>>>(a, keep, invalid);
    return cudaGetLastError();
}

extern "C" cudaError_t cloudsllm_kda_verify5(Arguments a, cudaStream_t stream) {
    if (!verify_shape(a.batch, a.steps, a.heads) || !valid(a) || !a.b || !a.f || !a.g ||
        !a.conv || !a.a_log || !a.dt_bias || !a.norm || !a.output || !a.journal)
        return cudaErrorInvalidValue;
    verify5<<<a.batch * a.heads, warps * 32, 0, stream>>>(a);
    return cudaGetLastError();
}

extern "C" cudaError_t cloudsllm_kda_replay4(Arguments a, const int* keep, int* invalid,
                                             cudaStream_t stream) {
    if (!verify_shape(a.batch, a.steps, a.heads) || !valid(a) || !a.journal || !keep || !invalid ||
        ((reinterpret_cast<std::uintptr_t>(a.state) | reinterpret_cast<std::uintptr_t>(a.journal)) & 15))
        return cudaErrorInvalidValue;
    replay4<<<a.batch * a.heads * 4, dim, 0, stream>>>(a, keep, invalid);
    return cudaGetLastError();
}

}  // namespace cloudsllm::kda
