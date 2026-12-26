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

// Reuse one 16-key fragment across adjacent query tokens. Eight warps
// share the projected query heads. Keep the same K order, BF16 inputs,
// FP32 accumulators and four-lane weighted reduction as index_scores.
template<int Q>
__global__ void tiled_scores(Layout m,const bf* q,const bf* weights,const bf* index,
                             float* out) {
    constexpr int warps=8, vectors=Q*num_heads*index_dim/8;
    __shared__ uint4 shared_q[vectors];
    const int row=blockIdx.y*Q,b=row/m.steps;
    const int lane=threadIdx.x, pair=lane&3, r=lane/4;
    const int first=(blockIdx.x*warps+threadIdx.y)*16;
    const int last=m.lengths[b]+row%m.steps+Q-1;
    const int tid=threadIdx.y*32+lane;

    if (int(blockIdx.x)*warps*16*ranks+m.rank<=last) {
        auto* base=reinterpret_cast<const uint4*>(q+row*num_heads*index_dim);
        #pragma unroll
        for (int i=tid;i<vectors;i+=warps*32) {
            // Alternate the lower and upper halves of each 8-vector strip
            // on odd rows, so 8 lanes reading two rows use distinct banks.
            int swizzle=i^(((i/16)&1)*4);
            unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(shared_q+swizzle));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(addr),"l"(base+i):"memory");
        }
        asm volatile("cp.async.commit_group;":::"memory");
        asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
    }
    if (first>=m.local_span) return;
    out+=size_t(row)*m.local_span+first;
    if (first*ranks+m.rank>last) {
        if (lane<16 && first+lane<m.local_span) {
            #pragma unroll
            for (int t=0;t<Q;++t) out[t*m.local_span+lane]=-CUDART_INF_F;
        }
        return;
    }
    auto get_key=[&](int k)->const uint4* {
        if (k*ranks+m.rank>last) k=first;
        return reinterpret_cast<const uint4*>(index+size_t(slot(m,b,k))*index_dim);
    };
    const auto k0=get_key(first+r),k1=get_key(first+r+8);
    float4 acc[4*Q]={};
    #pragma unroll
    for (int j=0;j<16;j+=4) {
        int col=j+pair;
        uint4 a=k0[col],b1=k1[col];
        #pragma unroll
        for (int h=0;h<4*Q;++h) {
            auto v=shared_q[(8*h+r)*16+(col^((r&1)*4))];
            accumulate(acc[h],a.x,b1.x,a.y,b1.y,v.x,v.y);
            accumulate(acc[h],a.z,b1.z,a.w,b1.w,v.z,v.w);
        }
    }
    weights+=row*num_heads+2*pair;
    #pragma unroll
    for (int t=0;t<Q;++t) {
        float x=0, y=0;
        #pragma unroll
        for (int j=0;j<4;++j) {
            int h=t*4+j;
            float a=float(weights[h*8]),d=float(weights[h*8+1]);
            x+=a*fmaxf(acc[h].x,0)+d*fmaxf(acc[h].y,0);
            y+=a*fmaxf(acc[h].z,0)+d*fmaxf(acc[h].w,0);
        }
        #pragma unroll
        for (int d=2;d;d>>=1) {
            x+=__shfl_xor_sync(0xffffffff,x,d);
            y+=__shfl_xor_sync(0xffffffff,y,d);
        }
        if (!pair) {
            int end=last-(Q-1-t);
            out[t*m.local_span+r]=(first+r)*ranks+m.rank<=end?x/64.f:-CUDART_INF_F;
            if (first+r+8<m.local_span)
                out[t*m.local_span+r+8]=(first+r+8)*ranks+m.rank<=end?y/64.f:-CUDART_INF_F;
        }
    }
}
// A warp covers one or two adjacent 16-key fragments. Hold BF16 keys in
// registers for the entire query group. Only one query's FP32 accumulators
// are live at a time, and every Q fragment feeds both sets of MMAs.
template<int Q>
__device__ __forceinline__ void stage_queries(const bf* q, uint4* smem, int tid) {
    constexpr int vectors = Q*num_heads*index_dim/8;
    auto* src = reinterpret_cast<const uint4*>(q);
    static_assert(vectors%256==0);
    #pragma unroll
    for (int j=0; j<vectors/256; ++j) {
        int i=tid+256*j;
        int swizzle = i ^ (((i/16)&1)*4);
        auto dst = static_cast<unsigned>(__cvta_generic_to_shared(smem+swizzle));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(dst),"l"(src+i):"memory");
    }
    asm volatile("cp.async.commit_group;":::"memory");
}

template<int Q,int Groups,int Parts=2>
__global__ void reuse_scores(Layout m, const bf* q, const bf* weights, const bf* index,
                             float* out) {
    constexpr int warps=8, columns=warps*16*Parts, tokens=Q*Groups;
    static_assert((Q==4 && (Groups==1 || Groups==2)) || (Q==5 && Groups==1));
    static_assert(Parts==1 || Parts==2);
    static_assert(num_heads==32 && index_dim==128);
    __shared__ uint4 shared_q[Q*num_heads*index_dim/8];
    int row=blockIdx.y*tokens, b=row/m.steps;
    int lane=threadIdx.x, tid=threadIdx.y*32+lane, pair=lane&3, r=lane>>2;
    int tile=blockIdx.x*columns;
    int first=tile+threadIdx.y*16*Parts;
    int end0=m.lengths[b]+row%m.steps, last=end0+tokens-1;
    out += size_t(row)*m.local_span;
    // Block-uniform exit. Fill the dense tail for both IPC and AllToAll.
    if (tile*ranks+m.rank>last) {
        if (tid<columns && tile+tid<m.local_span) {
            #pragma unroll
            for (int t=0;t<tokens;++t) out[t*m.local_span+tile+tid]=-CUDART_INF_F;
        }
        return;
    }
    q += row*num_heads*index_dim;
    weights += row*num_heads+pair*2;
    stage_queries<Q>(q,shared_q,tid);
    // All lanes, even in a partial tile, participate in the warp MMA and
    // the CTA barrier. Redirect unused key loads to the tile's first live key.
    auto address=[&](int local) {
        if (local*ranks+m.rank>last) local=tile;
        return reinterpret_cast<const uint4*>(index+size_t(slot(m,b,local))*index_dim);
    };
    uint4 lo[Parts][4],hi[Parts][4];
    #pragma unroll
    for (int part=0;part<Parts;++part) {
        auto* a=address(first+part*16+r);
        auto* c=address(first+part*16+r+8);
        #pragma unroll
        for (int j=0;j<4;++j) {
            lo[part][j]=a[4*j+pair];
            hi[part][j]=c[4*j+pair];
        }
    }
    #pragma unroll
    for (int group=0;group<Groups;++group) {
        if (group) {
            __syncthreads();
            stage_queries<Q>(q+group*Q*num_heads*index_dim,shared_q,tid);
        }
        asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
        #pragma unroll 1
        for (int t=0;t<Q;++t) {
            float4 acc[Parts][4]={};
            #pragma unroll
            for (int j=0;j<4;++j) {
                int col=4*j+pair;
                #pragma unroll
                for (int h=0;h<4;++h) {
                    auto v=shared_q[((t*4+h)*8+r)*16+(col^((r&1)*4))];
                    #pragma unroll
                    for (int part=0;part<Parts;++part) {
                        auto a=lo[part][j], c=hi[part][j];
                        accumulate(acc[part][h],a.x,c.x,a.y,c.y,v.x,v.y);
                        accumulate(acc[part][h],a.z,c.z,a.w,c.w,v.z,v.w);
                    }
                }
            }
            int step=group*Q+t;
            #pragma unroll
            for (int part=0;part<Parts;++part) {
                float x=0, y=0;
                #pragma unroll
                for (int h=0;h<4;++h) {
                    int k=step*num_heads+h*8;
                    float a=float(weights[k]), d=float(weights[k+1]);
                    x+=a*fmaxf(acc[part][h].x,0)+d*fmaxf(acc[part][h].y,0);
                    y+=a*fmaxf(acc[part][h].z,0)+d*fmaxf(acc[part][h].w,0);
                }
                #pragma unroll
                for (int d=2;d;d>>=1) {
                    x+=__shfl_xor_sync(0xffffffff,x,d);
                    y+=__shfl_xor_sync(0xffffffff,y,d);
                }
                if (!pair) {
                    int i=first+16*part+r, end=end0+step;
                    if (i<m.local_span)
                        out[step*m.local_span+i]=i*ranks+m.rank<=end?x/64.f:-CUDART_INF_F;
                    if (i+8<m.local_span)
                        out[step*m.local_span+i+8]=(i+8)*ranks+m.rank<=end?y/64.f:-CUDART_INF_F;
                }
            }
        }
    }
}

__global__ void mask_padding(float* p,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) p[i]=-CUDART_INF_F;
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
cudaError_t score_tiled(Layout m,const bf* q,const bf* weights,const bf* index,
                        float* out,cudaStream_t stream) {
    int rows=m.batch*m.steps;
    if (m.steps%4 && m.steps!=5) return score(m,q,weights,index,out,stream);
    auto grid=dim3((m.local_span+127)/128,rows/(m.steps==5?5:4));
    if (m.steps==5)
        tiled_scores<5><<<grid,dim3(32,8),0,stream>>>(m,q,weights,index,out);
    else
        tiled_scores<4><<<grid,dim3(32,8),0,stream>>>(m,q,weights,index,out);
    auto err=cudaGetLastError();
    if (err!=cudaSuccess) return err;
    int padding=((8-rows%8)%8)*m.local_span;
    if (padding) mask_padding<<<(padding+255)/256,256,0,stream>>>(out+size_t(rows)*m.local_span,padding);
    return cudaGetLastError();
}
cudaError_t score_reuse(Layout m,const bf* q,const bf* weights,const bf* index,
                        float* out,cudaStream_t stream,int group) {
    int rows=m.batch*m.steps;
    dim3 block(32,8);
    int tiles=(m.local_span+255)/256;
    if (group==16 && m.steps%8==0)
        reuse_scores<4,2,1><<<dim3((m.local_span+127)/128,rows/8),block,0,stream>>>(m,q,weights,index,out);
    else if (group==8 && m.steps%8==0)
        reuse_scores<4,2><<<dim3(tiles,rows/8),block,0,stream>>>(m,q,weights,index,out);
    else if ((group==4 || group==8) && m.steps%4==0)
        reuse_scores<4,1><<<dim3(tiles,rows/4),block,0,stream>>>(m,q,weights,index,out);
    else if (group==5 && m.steps==5)
        reuse_scores<5,1><<<dim3(tiles,rows/5),block,0,stream>>>(m,q,weights,index,out);
    else return score_tiled(m,q,weights,index,out,stream);
    auto err=cudaGetLastError();
    if (err!=cudaSuccess) return err;
    int padding=((8-rows%8)%8)*m.local_span;
    if (padding) mask_padding<<<(padding+255)/256,256,0,stream>>>(out+size_t(rows)*m.local_span,padding);
    return cudaGetLastError();
}
cudaError_t gather(Layout map, Peers peers, const int64_t* selected, int count,
                   int first, int n, bf* out, cudaStream_t stream) {
    gather_rows<<<dim3(count,n),64,0,stream>>>(map,peers,selected,count,first,out);
    return cudaGetLastError();
}
} // namespace cloudsllm::dcp
