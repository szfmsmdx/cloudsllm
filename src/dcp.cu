#include "cloudsllm/dcp.cuh"
#include <math_constants.h>

#include <cuda_fp8.h>

namespace cloudsllm::dcp {
namespace {
// Every page contributes exactly 8 keys to each rank. Do not read page
// entries past the request length: those slots are free or belong to a peer.
__device__ int slot(Layout m, int b, int local) {
    int page = m.pages[b * m.columns + (local >> 3)];
    if (page < 0 || page >= m.rows / 8) __trap();
    return page * 8 + (local & 7);
}

__global__ void write_rows(Layout m, const bf* kv, const bf* keys,
                           uint8_t* values, bf* index) {
    const int row = blockIdx.x, b = row / m.steps;
    int p = m.lengths[b] + row % m.steps;
    if (p < 0 || p >= m.local_span * ranks) __trap();
    if (p % ranks != m.rank) return;
    int local = slot(m,b,p / ranks);
    int i = threadIdx.x;
    for (int col = i; col < kv_dim / 2; col += blockDim.x) {
        auto pair = reinterpret_cast<const __nv_bfloat162*>(kv)[row * (kv_dim / 2) + col];
        reinterpret_cast<__nv_fp8x2_e4m3*>(values)[size_t(local)*(kv_dim/2)+col] =
            __nv_fp8x2_e4m3(pair);
    }
    if (i < index_dim) index[size_t(local)*index_dim+i] = keys[row*index_dim+i];
}

__device__ void accumulate(float4& v, unsigned a, unsigned b, unsigned c, unsigned d,
                            unsigned x, unsigned y) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(v.x), "+f"(v.y), "+f"(v.z), "+f"(v.w)
        : "r"(a), "r"(b), "r"(c), "r"(d), "r"(x), "r"(y));
}

// A warp computes 16 causal positions by 32 query heads. Reduce ReLU(dot)
// with the per-query weights before storing anything to device memory.
__global__ void index_scores(Layout m, const bf* q, const bf* weights, const bf* index,
                             float* out, int padded) {
    const int row = blockIdx.y;
    const int lane = threadIdx.x, pair = lane & 3;
    const int first = (blockIdx.x * 4 + threadIdx.y) * 16;
    if (first >= m.local_span || row >= padded) return;
    out += size_t(row) * m.local_span + first;
    const int b = row / m.steps;
    int last = row < m.batch*m.steps ? m.lengths[b] + row % m.steps : -1;
    if (first*ranks + m.rank > last) {
        if (lane < 16 && first + lane < m.local_span) out[lane] = -CUDART_INF_F;
        return;
    }
    const int r = lane >> 2;
    auto key_at = [&](int k) -> const bf* {
        // Tail values are discarded below, but every active lane must issue MMA.
        if (k*ranks + m.rank > last) k = first;
        return index + size_t(slot(m,b,k)) * index_dim;
    };
    const auto k0 = key_at(first+r), k1 = key_at(first+r+8);
    q += row*num_heads*index_dim + r*index_dim;
    weights += row*num_heads + pair*2;
    float4 accum[4] = {};
    #pragma unroll
    for (int j=0; j<index_dim; j+=32) {
        int i = j + pair*8;
        const auto a = *reinterpret_cast<const uint4*>(k0+i);
        const auto b1 = *reinterpret_cast<const uint4*>(k1+i);
        #pragma unroll
        for (int h=0; h<4; ++h) {
            const auto vec = *reinterpret_cast<const uint4*>(q+8*h*index_dim+i);
            accumulate(accum[h],a.x,b1.x,a.y,b1.y,vec.x,vec.y);
            accumulate(accum[h],a.z,b1.z,a.w,b1.w,vec.z,vec.w);
        }
    }
    float lo = 0, hi = 0;
    #pragma unroll
    for (int h=0; h<4; ++h) {
        float u = float(weights[8*h]), v = float(weights[8*h+1]);
        lo += u*fmaxf(accum[h].x,0) + v*fmaxf(accum[h].y,0);
        hi += u*fmaxf(accum[h].z,0) + v*fmaxf(accum[h].w,0);
    }
    #pragma unroll
    for (int d=2; d; d>>=1) {
        lo += __shfl_xor_sync(0xffffffff,lo,d);
        hi += __shfl_xor_sync(0xffffffff,hi,d);
    }
    if (!pair) {
        out[r] = (first+r)*ranks + m.rank <= last ? lo/64.f : -CUDART_INF_F;
        if (first+r+8 < m.local_span)
            out[r+8] = (first+r+8)*ranks + m.rank <= last ? hi/64.f : -CUDART_INF_F;
    }
}

__global__ void gather_rows(Layout m, Peers peers, const int64_t* ids, int count,
                            int first, bf* out) {
    const int row = blockIdx.y, col = blockIdx.x;
    const auto dst = (size_t(row)*count+col)*kv_dim;
    const int64_t encoded = ids[size_t(row)*count+col];
    const int global = first + row;
    uint4 data{};
    if (encoded >= 0 && global < m.batch*m.steps) {
        const int peer = encoded / m.local_span, local = encoded % m.local_span;
        const int b = global / m.steps;
        if (peer >= ranks || local*ranks+peer > m.lengths[b] + global%m.steps) __trap();
        const int source = slot(m,b,local);
        const uint8_t* x = peers.kv[peer] + size_t(source)*kv_dim;
        if (threadIdx.x < kv_dim/16) data = reinterpret_cast<const uint4*>(x)[threadIdx.x];
    }
    if (threadIdx.x < kv_dim/16) {
        const auto bytes = reinterpret_cast<const __nv_fp8x2_e4m3*>(&data);
        auto y = reinterpret_cast<__nv_bfloat162*>(out+dst+threadIdx.x*16);
        #pragma unroll
        for (int i=0; i<8; ++i) y[i] = __float22bfloat162_rn(static_cast<float2>(bytes[i]));
    }
}
} // namespace

cudaError_t store(Layout map, const bf* kv, const bf* keys, uint8_t* values,
                  bf* index, cudaStream_t stream) {
    write_rows<<<map.batch*map.steps,128,0,stream>>>(map,kv,keys,values,index);
    return cudaGetLastError();
}
cudaError_t score(Layout map, const bf* q, const bf* weights, const bf* index,
                  float* scores, cudaStream_t stream) {
    int padded = ((map.batch*map.steps+7)/8)*8;
    index_scores<<<dim3((map.local_span+63)/64,padded),dim3(32,4),0,stream>>>(
        map,q,weights,index,scores,padded);
    return cudaGetLastError();
}
cudaError_t gather(Layout map, Peers peers, const int64_t* selected, int count,
                   int first, int n, bf* out, cudaStream_t stream) {
    gather_rows<<<dim3(count,n),64,0,stream>>>(map,peers,selected,count,first,out);
    return cudaGetLastError();
}
} // namespace cloudsllm::dcp
