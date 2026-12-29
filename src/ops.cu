#include "cloudsllm/ops.cuh"
#include <cstdint>

namespace cloudsllm::ops {
namespace {
constexpr int hidden = 7168, threads = 512;
constexpr float eps = 1e-5f;
__device__ float warp_sum(float v) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffff, v, d);
    return v;
}

template<int N>
__device__ float sum(float v, float* tmp) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    v = warp_sum(v);
    if (!lane) tmp[warp] = v;
    __syncthreads();
    float result = warp_sum(lane < N / 32 ? tmp[lane] : 0.f);
    __syncthreads();
    return result;
}

template<class T>
__global__ void norm_rows(const T* x, const bf* w, bf* y, int width, int stride) {
    __shared__ float tmp[32];
    x += static_cast<size_t>(blockIdx.x) * stride;
    y += static_cast<size_t>(blockIdx.x) * width;
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += 256) {
        float v = float(x[i]);
        ss = fmaf(v, v, ss);
    }
    float s = rsqrtf(sum<256>(ss, tmp) / width + eps);
    for (int i = threadIdx.x; i < width; i += 256)
        y[i] = __float2bfloat16_rn(float(x[i]) * s * float(w[i]));
}

#ifdef CLOUDSLLM_QA_RMS
// Q-A, BF16, width 1536. Cache all six 256-element strips in registers.
// Pack adjacent lanes but keep norm_rows' FMA sequence and XOR reduction tree.
template<int W> struct alignas(2 * W) Pack { bf v[W]; };

template<int W, int Rows>
__global__ void qa_rms(const bf* x, const bf* weight, bf* y) {
    static_assert((W == 2 && Rows == 1) || (W == 8 && Rows == 4));
    constexpr int width = 1536, lanes = 256 / W, subgroup = 32 / W;
    const int row = blockIdx.x * Rows + threadIdx.y, tid = threadIdx.x;
    const auto* input = reinterpret_cast<const Pack<W>*>(x + row * width);
    const auto* gamma = reinterpret_cast<const Pack<W>*>(weight);
    auto* output = reinterpret_cast<Pack<W>*>(y + row * width);
    Pack<W> data[6];
    float ss[W] = {};
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        data[i] = input[i * lanes + tid];
        #pragma unroll
        for (int j = 0; j < W; ++j) {
            float v = float(data[i].v[j]);
            ss[j] = fmaf(v, v, ss[j]);
        }
    }
    #pragma unroll
    for (int d = subgroup / 2; d; d >>= 1) {
        #pragma unroll
        for (int j = 0; j < W; ++j)
            ss[j] += __shfl_xor_sync(0xffffffff, ss[j], d);
    }
    #pragma unroll
    for (int d = W / 2; d; d >>= 1) {
        #pragma unroll
        for (int j = 0; j < d; ++j) ss[j] += ss[j + d];
    }
    float total = ss[0];
    if constexpr (lanes == 32) {
        #pragma unroll
        for (int d = 16; d >= subgroup; d >>= 1)
            total += __shfl_xor_sync(0xffffffff, total, d);
    } else {
        __shared__ float partial[8];
        if (tid % subgroup == 0) partial[tid / subgroup] = total;
        __syncthreads();
        total = partial[tid % 8];
        #pragma unroll
        for (int d = 4; d; d >>= 1) total += __shfl_xor_sync(0xffffffff, total, d);
    }
    float scale = rsqrtf(total / width + eps);
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        Pack<W> g = gamma[i * lanes + tid], result;
        #pragma unroll
        for (int j = 0; j < W; ++j)
            result.v[j] = __float2bfloat16_rn(float(data[i].v[j]) * scale * float(g.v[j]));
        output[i * lanes + tid] = result;
    }
}
#endif

__global__ void mix_rows(Mix a) {
    __shared__ float tmp[32], logits[9];
    const int tid = threadIdx.x;
    const auto row = static_cast<size_t>(blockIdx.x) * hidden;
    if (a.count > 1) {
        for (int r = 0; r < a.count; ++r) {
            const auto x = a.residual[r] + row;
            float ss = 0.f, dot = 0.f;
            #pragma unroll
            for (int c = tid; c < hidden; c += threads) {
                float v = float(x[c]);
                dot = fmaf(v, a.query[c], dot);
                ss = fmaf(v, v, ss);
            }
            dot = warp_sum(dot);
            ss = warp_sum(ss);
            if ((tid & 31) == 0) {
                tmp[tid / 32] = dot;
                tmp[16 + tid / 32] = ss;
            }
            __syncthreads();
            if (tid < 32) {
                float total = warp_sum(tid < 16 ? tmp[tid] : 0.f);
                float sq = warp_sum(tid >= 16 ? tmp[tid] : 0.f);
                if (tid == 0) logits[r] = total * rsqrtf(sq / hidden + eps);
            }
            __syncthreads();
        }
        if (!tid) {
            float m = logits[0], z = 0;
            for (int i = 1; i < a.count; ++i) m = fmaxf(m, logits[i]);
            for (int i = 0; i < a.count; ++i) z += (logits[i] = expf(logits[i] - m));
            for (int i = 0; i < a.count; ++i) logits[i] /= z;
        }
    } else if (!tid) logits[0] = 1;
    __syncthreads();
    constexpr int n = hidden / threads;
    float v[n] = {};
    for (int r = 0; r < a.count; ++r) {
        const auto x = a.residual[r] + row;
        #pragma unroll
        for (int j = 0; j < n; ++j)
            v[j] = fmaf(logits[r], float(x[tid + j * threads]), v[j]);
    }
    float ss = 0;
    #pragma unroll
    for (int j = 0; j < n; ++j) {
        const bf m = __float2bfloat16_rn(v[j]);
        if (a.mixed) a.mixed[row + tid + j * threads] = m;
        v[j] = float(m);
        ss = fmaf(v[j], v[j], ss);
    }
    float scale = rsqrtf(sum<threads>(ss, tmp) / hidden + eps);
    #pragma unroll
    for (int j = 0; j < n; ++j) {
        int col = tid + j * threads;
        a.normalized[row + col] = __float2bfloat16_rn(v[j] * scale * float(a.gamma[col]));
    }
}

__global__ void activate(const bf* z, bf* y, int width, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int base = i + (i / width) * width;
    float g = float(z[base]), u = float(z[base + width]);
    float a = (4.f * tanhf(0.25f * g)) / (1.f + expf(-g));
    y[i] = __float2bfloat16_rn(a * (25.f * tanhf(0.04f * u)));
}
}

cudaError_t mix_norm(Mix inputs, int rows, cudaStream_t stream) {
    if (rows <= 0 || inputs.count < 1 || inputs.count > 9) return cudaErrorInvalidValue;
    mix_rows<<<rows,threads,0,stream>>>(inputs);
    return cudaGetLastError();
}

cudaError_t normalize(const void* x, bool fp32, const bf* gamma, bf* out,
                      int rows, int width, int stride, cudaStream_t stream) {
    if (rows <= 0 || width <= 0 || stride < width) return cudaErrorInvalidValue;
#ifdef CLOUDSLLM_QA_RMS
    if (!fp32 && width == 1536 && stride == width && (rows == 2048 || rows == 4096) &&
        ((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(gamma) |
          reinterpret_cast<std::uintptr_t>(out)) & 15) == 0) {
        const auto* input = static_cast<const bf*>(x);
        if (rows == 4096)
            qa_rms<8,4><<<rows / 4,dim3(32,4),0,stream>>>(input,gamma,out);
        else
            qa_rms<2,1><<<rows,128,0,stream>>>(input,gamma,out);
        return cudaGetLastError();
    }
#endif
    if (fp32) norm_rows<<<rows,256,0,stream>>>(static_cast<const float*>(x),gamma,out,width,stride);
    else norm_rows<<<rows,256,0,stream>>>(static_cast<const bf*>(x),gamma,out,width,stride);
    return cudaGetLastError();
}

cudaError_t situ(const bf* x, bf* y, int rows, int width, cudaStream_t stream) {
    if (width <= 0 || rows <= 0 || rows > 1073741823 / width) return cudaErrorInvalidValue;
    activate<<<(rows * width + 255) / 256,256,0,stream>>>(x,y,width,rows*width);
    return cudaGetLastError();
}
} // namespace cloudsllm::ops
