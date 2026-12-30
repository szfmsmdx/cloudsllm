// K3.1 router. Use precise expf and FP32 division, not --use_fast_math.
// For ties the mode-8 specialization restores the order observed for ATen
// sorted topk on this build; qualify again after changing PyTorch or CUDA.
#include "router3.hpp"

namespace cloudsllm {
namespace {
__device__ __forceinline__ float logistic(float x) { return 1.f/(1.f+expf(-x)); }

__device__ __forceinline__ unsigned order(float v) {
    unsigned u = __float_as_uint(v);
    return u ^ ((u >> 31) ? 0xffffffffu : 0x80000000u);
}

__device__ __forceinline__ uint2 choose(uint2 a, uint2 b) {
    return a.x >= b.x ? a : b;  // left first; stable across lane segments
}

// All 32 lanes take part. Rank r returns in lane r, lanes >=16 are padding.
__device__ __forceinline__ uint2 winners(uint2 (&v)[4]) {
    const int lane=threadIdx.x%32;
    uint2 result{};
    #pragma unroll 4
    for (int r=0; r<16; ++r) {
        const uint2 best=choose(choose(v[0],v[1]),choose(v[2],v[3]));
        const unsigned key=__reduce_max_sync(0xffffffffu,best.x);
        const int lead=__ffs(__ballot_sync(0xffffffffu,key==best.x))-1;
        const unsigned id=__shfl_sync(0xffffffffu,best.y,lead);
        if (lane==r) result=make_uint2(key,id);
        #pragma unroll
        for(int k=0;k<4;++k) if(v[k].y==id) v[k].x=0;
    }
    return result;
}

// A tied ATen small-K sort follows two steps: gather all strictly better
// experts in expert order, append the required threshold ties, then bitonic
// compare/exchange (SortUtils.cuh). Probe both 16 and padded-32 networks.
// Unique winners do not enter this path.
template<int Width>
__device__ __forceinline__ uint2 restore_ties(uint2 u,uint2* pool) {
    const unsigned all=0xffffffffu;
    const int lane=threadIdx.x&31;
    unsigned next=__shfl_down_sync(all,u.x,1);
    if(!__any_sync(all,lane<15 && u.x==next)) return u;
    const unsigned cutoff=__shfl_sync(all,u.x,15);
    const unsigned order_key=u.y+(u.x==cutoff?1024:0);
    int rank=0;
    #pragma unroll
    for(int j=0;j<16;++j) rank+=(__shfl_sync(all,order_key,j)<order_key);
    if(lane<16) pool[rank]=u;
    __syncwarp();
    u=lane<16?pool[lane]:make_uint2(0,0);
    // With 16 valid entries and padding, the final size-32 merge compares
    // each valid key to an invalid key first (never swaps). Skip that stage.
    #pragma unroll
    for(int size=2;size<=Width;size*=2) {
        #pragma unroll
        for(int d=(size==32?8:size/2);d;d/=2) {
            const uint2 v={__shfl_xor_sync(all,u.x,d),__shfl_xor_sync(all,u.y,d)};
            const bool left_greater=(lane&d) ? v.x>u.x : u.x>v.x;
            if(left_greater==bool(lane&size)) u=v;
        }
    }
    return u;
}

// Select the 16th largest of 32 disjoint group maxima. This is always <=
// the true cutoff, so filtering by it cannot drop winners. Compact sets
// <=32 fit one warp; crowded groups and ties can use the full exact merge.
template<int Covers,bool RankUnique>
__device__ __forceinline__ uint2 compact_rank(uint2 (&v)[4],uint2* pool) {
    __shared__ unsigned maxima[224],cut[Covers],n;
    const unsigned all=0xffffffffu;
    const int t=threadIdx.x,lane=t&31,warp=t/32;
    if(!t) n=0;
    maxima[t]=max(max(v[0].x,v[1].x),max(v[2].x,v[3].x));
    __syncthreads();
    if(warp<Covers) {
        unsigned a=maxima[lane];
        #pragma unroll
        for(int j=1;j<7;++j) {
            // For each additional cover permute each 32-wide row. Each
            // cover still partitions all 896 experts into 32 disjoint sets.
            const int k=(lane+13*j*warp)&31;
            a=max(a,maxima[k+j*32]);
        }
        int rank=0;
        #pragma unroll
        for(int j=0;j<32;++j) {
            unsigned b=__shfl_sync(all,a,j);
            rank+=b>a || (b==a && j<lane);
        }
        if(rank==15) cut[warp]=a;
    }
    __syncthreads();
    unsigned floor=cut[0];
    #pragma unroll
    for(int j=1;j<Covers;++j) floor=max(floor,cut[j]);
    unsigned hit=0;
    #pragma unroll
    for(int j=0;j<4;++j) hit+=v[j].x>=floor;
    if(hit) {
        unsigned slot=atomicAdd(&n,hit);
        #pragma unroll
        for(int j=0;j<4;++j) if(v[j].x>=floor) {
            if(slot<32) pool[slot]=v[j];
            ++slot;
        }
    }
    __syncthreads();
    if(n>32) {
        uint2 local=winners(v);
        if(lane<16) pool[warp*16+lane]=local;
        __syncthreads();
        if(!warp) {
            #pragma unroll
            for(int j=0;j<4;++j)
                v[j]=lane<28 ? pool[lane*4+j] : make_uint2(0,0xffffffffu);
            return winners(v);
        }
    } else if(!warp) {
        uint2 a=lane<n ? pool[lane] : make_uint2(0,0xffffffffu);
        int rank=0;
        bool simple=false;
        if constexpr(RankUnique){
            unsigned peers=__match_any_sync(all,a.x);
            simple=!__any_sync(all,lane<n && __popc(peers)>1);
        }
        if(simple){
            #pragma unroll
            for(int j=0;j<32;j++)rank+=__shfl_sync(all,a.x,j)>a.x;
        } else {
            #pragma unroll
            for(int j=0;j<32;++j) {
                unsigned key=__shfl_sync(all,a.x,j);
                unsigned id=__shfl_sync(all,a.y,j);
                rank+=key>a.x || (key==a.x && id<a.y);
            }
        }
        __syncwarp();
        if(rank<16) pool[rank]=a;
        __syncwarp();
        return lane<16 ? pool[lane] : make_uint2(0,0);
    }
    return make_uint2(0,0);
}

__device__ __forceinline__ void save(float val,float* weights,int64_t* ids,
                                     int i,int id,bool normalize) {
    if(normalize) {
        float total=val;
        #pragma unroll
        for(int d=8;d>0;d>>=1)
            total+=__shfl_xor_sync(0xffffu << (threadIdx.x & 16),total,d,16);
        val/=total;
    }
    weights[i]=val;
    if(ids) ids[i]=id;
}

template<int Ties=0,int Covers=0,bool Cache=false,bool Unique=false>
__global__ void two_pass(const float* logits,const float* bias,float* weights,
                         int64_t* ids,bool normalize) {
    __shared__ uint2 pool[112];
    const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    const int j=threadIdx.x*4;
    const float* x=logits+blockIdx.x*896;
    float4 a=reinterpret_cast<const float4*>(x)[threadIdx.x];
    float4 b=reinterpret_cast<const float4*>(bias)[threadIdx.x];
    __shared__ float4 probs[Cache?224:1];
    float4 prob=make_float4(logistic(a.x),logistic(a.y),logistic(a.z),logistic(a.w));
    if constexpr(Cache)probs[threadIdx.x]=prob;
    uint2 v[4]={{order(prob.x+b.x),unsigned(j)},
                {order(prob.y+b.y),unsigned(j+1)},
                {order(prob.z+b.z),unsigned(j+2)},
                {order(prob.w+b.w),unsigned(j+3)}};
    uint2 global{};
    if constexpr(Covers>0) {
        global=compact_rank<Covers,Unique>(v,pool);
    } else {
        uint2 local=winners(v);
        if(lane<16) pool[warp*16+lane]=local;
        __syncthreads();
        if(!warp) {
            #pragma unroll
            for(int k=0;k<4;++k)
                v[k]=lane<28 ? pool[lane*4+k] : make_uint2(0,0xffffffffu);
            global=winners(v);
        }
    }
    if(!warp) {
        if constexpr(Ties) global=restore_ties<Ties>(global,pool);
        if(lane<16) save(Cache?reinterpret_cast<float*>(probs)[global.y]:logistic(x[global.y]),weights,ids,
                         blockIdx.x*16+lane,int(global.y),normalize);
    }
}
} // namespace

extern "C" cudaError_t cloudsllm_router3(int rows, const float* logits,
    const float* bias, float* weights, std::int64_t* ids, cudaStream_t stream) {
    if ((!router7_rows(rows) && rows != 512 && rows != 1024 && rows != 2048 && rows != 4096) ||
        !logits || !bias || !weights || !ids ||
        ((std::uintptr_t(logits) | std::uintptr_t(bias)) & 15))
        return cudaErrorInvalidValue;
    two_pass<32,2,true><<<rows,224,0,stream>>>(logits,bias,weights,ids,true);
    return cudaGetLastError();
}
} // namespace cloudsllm
