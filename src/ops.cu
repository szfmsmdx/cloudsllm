#include "cloudsllm/ops.cuh"
#include <cstdlib>
#include <cstring>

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

// Each thread owns exactly fourteen columns. Hold its BF16 residuals in
// pairs across the softmax, avoiding the second read of all K input rows.
// One warp per residual reduces all the partials after a single barrier.
// The column and warp reduction order is identical to mix_rows.
template<int K>
__global__ __launch_bounds__(threads,1) void cached_rows(Mix a) {
    constexpr int elements=hidden/threads, pairs=elements/2;
    static_assert(threads==512 && elements==14 && K<=9);
    __shared__ float partial[K][32], logits[K], tmp[32];
    int tid=threadIdx.x, warp=tid/32, lane=tid%32;
    auto base=size_t(blockIdx.x)*hidden+tid;
    __nv_bfloat162 values[K][pairs];
    float query[elements];
    #pragma unroll
    for (int i=0;i<elements;++i) query[i]=a.query[tid+i*threads];
    #pragma unroll
    for (int r=0;r<K;++r) {
        auto x=a.residual[r]+base;
        float dot=0, ss=0;
        #pragma unroll
        for (int i=0;i<pairs;++i) {
            bf lo=x[(2*i)*threads], hi=x[(2*i+1)*threads];
            values[r][i]=__halves2bfloat162(lo,hi);
            dot=fmaf(float(lo),query[2*i],dot);
            dot=fmaf(float(hi),query[2*i+1],dot);
            ss=fmaf(float(lo),float(lo),ss);
            ss=fmaf(float(hi),float(hi),ss);
        }
        dot=warp_sum(dot);
        ss=warp_sum(ss);
        if (!lane) {
            partial[r][warp]=dot;
            partial[r][16+warp]=ss;
        }
    }
    __syncthreads();
    if (warp<K) {
        float d=partial[warp][lane];
        float total=warp_sum(lane<16?d:0.f);
        float sq=warp_sum(lane>=16?d:0.f);
        if (!lane) logits[warp]=total*rsqrtf(sq/hidden+eps);
    }
    __syncthreads();
    if (!tid) {
        float maximum=logits[0], denom=0;
        #pragma unroll
        for (int i=1;i<K;++i) maximum=fmaxf(maximum,logits[i]);
        #pragma unroll
        for (int i=0;i<K;++i) denom+=(logits[i]=expf(logits[i]-maximum));
        #pragma unroll
        for (int i=0;i<K;++i) logits[i]/=denom;
    }
    __syncthreads();
    float v[elements]={};
    #pragma unroll
    for (int r=0;r<K;++r) {
        #pragma unroll
        for (int i=0;i<pairs;++i) {
            float2 x=__bfloat1622float2(values[r][i]);
            v[2*i]=fmaf(logits[r],x.x,v[2*i]);
            v[2*i+1]=fmaf(logits[r],x.y,v[2*i+1]);
        }
    }
    float ss=0;
    #pragma unroll
    for (int i=0;i<elements;++i) {
        bf m=__float2bfloat16_rn(v[i]);
        if (a.mixed) a.mixed[base+i*threads]=m;
        v[i]=float(m);
        ss=fmaf(v[i],v[i],ss);
    }
    float scale=rsqrtf(sum<threads>(ss,tmp)/hidden+eps);
    #pragma unroll
    for (int i=0;i<elements;++i) {
        float gamma=float(a.gamma[tid+i*threads]);
        a.normalized[base+i*threads]=__float2bfloat16_rn(v[i]*scale*gamma);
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
    static const bool cached=[]{
        auto value=std::getenv("CLOUDSLLM_CACHE_RESIDUAL");
        return value && std::strcmp(value,"1")==0;
    }();
    if (cached) return mix_norm_cached(inputs,rows,stream);
    mix_rows<<<rows,threads,0,stream>>>(inputs);
    return cudaGetLastError();
}

cudaError_t mix_norm_cached(Mix inputs, int rows, cudaStream_t stream) {
    if (rows<=0) return cudaErrorInvalidValue;
    switch(inputs.count) {
        case 1: mix_rows<<<rows,threads,0,stream>>>(inputs); break;
        case 2: cached_rows<2><<<rows,threads,0,stream>>>(inputs); break;
        case 3: cached_rows<3><<<rows,threads,0,stream>>>(inputs); break;
        case 4: cached_rows<4><<<rows,threads,0,stream>>>(inputs); break;
        case 5: cached_rows<5><<<rows,threads,0,stream>>>(inputs); break;
        case 6: cached_rows<6><<<rows,threads,0,stream>>>(inputs); break;
        case 7: cached_rows<7><<<rows,threads,0,stream>>>(inputs); break;
        case 8: cached_rows<8><<<rows,threads,0,stream>>>(inputs); break;
        case 9: cached_rows<9><<<rows,threads,0,stream>>>(inputs); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t normalize(const void* x, bool fp32, const bf* gamma, bf* out,
                      int rows, int width, int stride, cudaStream_t stream) {
    if (rows <= 0 || width <= 0 || stride < width) return cudaErrorInvalidValue;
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
