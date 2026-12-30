#include "cloudsllm/select.cuh"
#include "cloudsllm/stripe7.hpp"
#include "index3.cuh"
#include <cub/block/block_scan.cuh>
#include <math_constants.h>
#include <cuda_fp16.h>
#include <type_traits>

namespace cloudsllm::dcp {
namespace {
constexpr int lanes=256, per_lane=16, tile=lanes*per_lane;
constexpr int bins=2048;
static_assert(ranks==8 && top_k==2048 && tile==4096);
static_assert(ranks==stripe7::peers && top_k==stripe7::top);
struct Cursor { unsigned prefix, needed; };
struct Pair { int above, equal; };
struct Sum {
    __device__ Pair operator()(Pair a, Pair b) const {
        return {a.above+b.above,a.equal+b.equal};
    }
};
struct Scratch {
    Cursor* cursor;
    int* histogram;
    Pair* offsets;
    unsigned* mask;
    Layout map;
    bool striped=false;

    __device__ int query(int n,int row) const {
        return striped ? stripe7::query(map.rank,row) : map.rank*n+row;
    }
};

// Round the causal length up by one page, with enough -inf entries to
// always select 2048 values. Both sender and receiver derive the same bound.
__device__ int width_for(Layout m,int query) {
    if (!m.lengths) return m.local_span;
    int end=query<m.batch*m.steps?m.lengths[query/m.steps]+query%m.steps+1:0;
    return stripe7::width(end);
}

template<bool Stripe>
__global__ void push_rows(Layout m,const float* local,ScorePeers peers,int n) {
    int row=blockIdx.y;
    int col=(blockIdx.x*blockDim.x+threadIdx.x)*4;
    int valid=width_for(m,row);
    if (col>=valid || col>=m.local_span) return;
    int dest=Stripe ? stripe7::owner(row) : row/n;
    int slot=Stripe ? stripe7::slot(row) : row%n;
    auto from=local+size_t(row)*m.local_span+col;
    auto to=peers.data[dest]+size_t(m.rank*n+slot)*m.local_span+col;
    *reinterpret_cast<float4*>(to)=*reinterpret_cast<const float4*>(from);
}

__global__ void enumerate_keys(Layout m,int first,int count,int64_t* ids) {
    int row=blockIdx.y, col=blockIdx.x*blockDim.x+threadIdx.x;
    if (col>=count) return;
    int query=first+row;
    bool valid=query<m.batch*m.steps && col<=m.lengths[query/m.steps]+query%m.steps;
    ids[row*count+col]=valid?(col%ranks)*m.local_span+col/ranks:-1;
}

__device__ unsigned ordered(float f) {
    // Masked positions use -inf. Canonicalize signed zeros before ordering.
    if (isnan(f) || f==CUDART_INF_F) __trap();
    unsigned bits=f==0.f?0u:__float_as_uint(f);
    return bits^((bits>>31)?0xffffffffu:0x80000000u);
}

// Tiles never straddle a peer boundary. The same key always occupies the
// same lane of the same peer-local tile, even in mixed-length batches.
struct Slice {
    const float* data;
    int width,base;
    __device__ Slice(const float* scores,int span,const Scratch& tmp) {
        int per=gridDim.x/ranks;
        int peer=blockIdx.x/per, first=(blockIdx.x%per)*tile;
        int valid=width_for(tmp.map,tmp.query(gridDim.y,blockIdx.y));
        width=min(tile,min(valid,span)-first);
        data=scores+size_t(peer*gridDim.y+blockIdx.y)*span+first;
        base=peer*span+first;
    }
};

template<int Shift,int Bits>
__global__ void histogram(const float* all,int span,Scratch tmp) {
    constexpr int size=1<<Bits;
    __shared__ int hist[size];
    int t=threadIdx.x,row=blockIdx.y;
    for (int i=t;i<size;i+=lanes) hist[i]=0;
    auto prior=Shift==21?0u:tmp.cursor[row].prefix;
    Slice input(all,span,tmp);
    if (input.width<=0) return;
    __syncthreads();
    // local_span is always a multiple of eight.
    #pragma unroll
    for (int pass=0;pass<per_lane/4;++pass) {
        int j=(pass*lanes+t)*4;
        float4 f{};
        if (j<input.width) f=*reinterpret_cast<const float4*>(input.data+j);
        float values[4]={f.x,f.y,f.z,f.w};
        #pragma unroll
        for (int k=0;k<4;++k) {
            unsigned key=ordered(values[k]);
            bool live=j<input.width;
            if constexpr (Shift<21) live&=(key>>(Shift+Bits))==prior;
            unsigned active=__ballot_sync(0xffffffffu,live);
            if (live) {
                unsigned digit=(key>>Shift)&(size-1);
                unsigned same=__match_any_sync(active,digit);
                if ((t&31)==__ffs(same)-1) atomicAdd(hist+digit,__popc(same));
            }
        }
    }
    __syncthreads();
    for (int i=t;i<size;i+=lanes)
        if (hist[i]) atomicAdd(tmp.histogram+row*bins+i,hist[i]);
}

template<int Shift,int Bits>
__global__ void refine(Scratch tmp) {
    constexpr int size=1<<Bits, block=512, items=size/block;
    using Scan=cub::BlockScan<int,block>;
    __shared__ typename Scan::TempStorage temp;
    int row=blockIdx.x;
    auto old=Shift==21?Cursor{0,top_k}:tmp.cursor[row];
    int high=size-1-threadIdx.x*items;
    int digits[items];
    #pragma unroll
    for (int i=0;i<items;++i) digits[i]=tmp.histogram[row*bins+high-i];
    int prefix[items];
    Scan(temp).ExclusiveSum(digits,prefix);
    __syncthreads();
    #pragma unroll
    for (int i=0;i<items;++i) {
        int within=int(old.needed)-prefix[i];
        if (within>0 && within<=digits[i])
            tmp.cursor[row]={(old.prefix<<Bits)|unsigned(high-i),unsigned(within)};
    }
}

// One bit per item for strictly larger keys and one for tied keys. Keep the
// bitmaps so the scatter doesn't read the entire score matrix a fifth time.
__global__ void classify(const float* all,int span,Scratch tmp) {
    int row=blockIdx.y,t=threadIdx.x;
    int flat=row*gridDim.x+blockIdx.x;
    auto cut=tmp.cursor[row].prefix;
    unsigned above=0,equal=0;
    Slice input(all,span,tmp);
    if (input.width<=0) {
        if (!t) tmp.offsets[flat]={0,0};
        return;
    }
    #pragma unroll
    for (int pass=0;pass<per_lane/4;++pass) {
        int j=(pass*lanes+t)*4;
        if (j>=input.width) break;
        auto f=*reinterpret_cast<const float4*>(input.data+j);
        float values[4]={f.x,f.y,f.z,f.w};
        #pragma unroll
        for (int k=0;k<4;++k) {
            auto key=ordered(values[k]);
            unsigned bit=1u<<(pass*4+k);
            if (key>cut) above|=bit;
            if (key==cut) equal|=bit;
        }
    }
    tmp.mask[flat*lanes+t]=above|(equal<<16);
    __shared__ int counts[2];
    if (t<2) counts[t]=0;
    __syncthreads();
    int a=__reduce_add_sync(0xffffffffu,__popc(above));
    int e=__reduce_add_sync(0xffffffffu,__popc(equal));
    if (!(t&31)) {
        atomicAdd(counts,a);
        atomicAdd(counts+1,e);
    }
    __syncthreads();
    if (!t) tmp.offsets[flat]={counts[0],counts[1]};
}

__global__ void offsets(Scratch tmp,int tiles) {
    using Scan=cub::BlockScan<Pair,lanes>;
    __shared__ typename Scan::TempStorage temp;
    auto p=tmp.offsets+blockIdx.x*tiles;
    int t=threadIdx.x;
    Pair count=t<tiles?p[t]:Pair{0,0},start;
    Scan(temp).ExclusiveScan(count,start,Pair{0,0},Sum{});
    if (t<tiles) p[t]=start;
}

__global__ void scatter(Scratch tmp,int span,int64_t* out) {
    using Scan=cub::BlockScan<Pair,lanes>;
    __shared__ typename Scan::TempStorage temp;
    int t=threadIdx.x,row=blockIdx.y,flat=row*gridDim.x+blockIdx.x;
    int per=gridDim.x/ranks;
    if (int(blockIdx.x%per)*tile>=width_for(tmp.map,tmp.query(gridDim.y,row))) return;
    auto cursor=tmp.cursor[row];
    auto mask=tmp.mask[flat*lanes+t];
    auto offset=tmp.offsets[flat];
    int strict=top_k-int(cursor.needed);
    unsigned a=mask&65535u,e=mask>>16;
    Pair pos;
    Scan(temp).ExclusiveScan(Pair{__popc(a),__popc(e)},pos,Pair{0,0},Sum{});
    int p=offset.above+pos.above,q=offset.equal+pos.equal;
    int base=(blockIdx.x/per)*span+(blockIdx.x%per)*tile+t*4;
    auto dst=out+row*top_k;
    while (a) {
        int bit=__ffs(a)-1;
        dst[p++]=base+(bit/4)*lanes*4+(bit%4);
        a&=a-1;
    }
    while (e && q<int(cursor.needed)) {
        int bit=__ffs(e)-1;
        dst[strict+q++]=cursor.prefix==ordered(-CUDART_INF_F)?-1:base+(bit/4)*lanes*4+(bit%4);
        e&=e-1;
    }
}

template<int Shift,int Bits>
cudaError_t select_pass(const float* all,int span,dim3 grid,Scratch tmp,cudaStream_t stream) {
    auto err=cudaMemsetAsync(tmp.histogram,0,grid.y*bins*sizeof(int),stream);
    if (err!=cudaSuccess) return err;
    histogram<Shift,Bits><<<grid,lanes,0,stream>>>(all,span,tmp);
    err=cudaGetLastError();
    if (err!=cudaSuccess) return err;
    refine<Shift,Bits><<<grid.y,512,0,stream>>>(tmp);
    return cudaGetLastError();
}

#ifdef CLOUDSLLM_SHORTLIST_TOPK
#include "select_shortlist.cuh"
#include "index3_pick.cuh"
#include "index4_pick.cuh"
#endif
} // namespace

extern "C" bool index4_available() {
#ifdef CLOUDSLLM_SHORTLIST_TOPK
    return true;
#else
    return false;
#endif
}

#ifdef CLOUDSLLM_SHORTLIST_TOPK
extern "C" cudaError_t index4_select(Layout m,const float* scores,int64_t* ids,
                                     void* work,size_t bytes,cudaStream_t stream) {
    int n=m.steps/ranks, span=m.local_span;
    if (!index3_panel(m) || !scores || !ids || !work || bytes<index3_scratch*n)
        return cudaErrorInvalidValue;
    auto cursor=static_cast<Cursor*>(work);
    Scratch s{cursor,reinterpret_cast<int*>(cursor+n),nullptr,nullptr,m};
    return adaptive::select(scores,ids,s,n,stream);
}
#else
extern "C" cudaError_t index4_select(Layout,const float*,int64_t*,void*,size_t,cudaStream_t) {
    return cudaErrorNotSupported;
}
#endif

extern "C" cudaError_t index3_select(Layout m,const float* scores,int64_t* ids,
                                     void* work,size_t bytes,cudaStream_t stream) {
    int n=m.steps/ranks, span=m.local_span;
    if (m.batch!=1 || !index3_steps(m.steps) || !m.lengths ||
        (m.steps>4096 && !index3_panel(m)) ||
        m.rank<0 || m.rank>=ranks || !scores || !ids || !work)
        return cudaErrorInvalidValue;
#ifdef CLOUDSLLM_SHORTLIST_TOPK
    // These subranges each admit Parts contiguous 4096-key tiles per
    // owner, with the final tile taking up to 512 extra keys.
    if (bytes>=index3_scratch*n) {
        auto cursor=static_cast<Cursor*>(work);
        Scratch s{cursor,reinterpret_cast<int*>(cursor+n),nullptr,nullptr,m};
        if (span>=4096 && span<=4608)
            return segmented::select<1>(scores,ids,s,n,stream);
        if (span>=16384 && span<=16896)
            return segmented::select<4>(scores,ids,s,n,stream);
        if (span>=40960 && span<=41472)
            return segmented::select<10>(scores,ids,s,n,stream);
    }
#endif
    return cloudsllm_select_rows(m,scores,n,ids,work,bytes,stream);
}

cudaError_t enumerate(Layout m,int first,int n,int count,int64_t* ids,cudaStream_t stream) {
    enumerate_keys<<<dim3((count+255)/256,n),256,0,stream>>>(m,first,count,ids);
    return cudaGetLastError();
}

extern "C" std::size_t cloudsllm_select_workspace(int n,int span) {
    if (n<1 || n>2048 || span<top_k/ranks || span>131072 || span%8) return 0;
    int tiles=((span+tile-1)/tile)*ranks;
    return n*(sizeof(Cursor)+bins*sizeof(int)+tiles*(sizeof(Pair)+lanes*sizeof(unsigned)));
}

extern "C" cudaError_t cloudsllm_select(const float* all,int n,int span,int64_t* out,
                                        void* work,size_t bytes,cudaStream_t stream) {
    Layout m{};
    m.local_span=span;
    return cloudsllm_select_rows(m,all,n,out,work,bytes,stream);
}

template<bool Stripe>
static cudaError_t push(Layout m,const float* local,ScorePeers peers,cudaStream_t stream) {
    int n=(m.batch*m.steps+7)/8;
    if (!m.lengths || !local || !cloudsllm_select_workspace(n,m.local_span) ||
        m.rank<0 || m.rank>=ranks) return cudaErrorInvalidValue;
    push_rows<Stripe><<<dim3((m.local_span+1023)/1024,n*ranks),256,0,stream>>>(m,local,peers,n);
    return cudaGetLastError();
}

extern "C" cudaError_t cloudsllm_push_scores(Layout m,const float* local,
                                             ScorePeers peers,cudaStream_t stream) {
    return push<false>(m,local,peers,stream);
}

cudaError_t push_stripe7(Layout m,const float* local,ScorePeers peers,cudaStream_t stream) {
    if (!stripe7::shape(m.batch,m.steps,m.local_span*ranks)) return cudaErrorInvalidValue;
    return push<true>(m,local,peers,stream);
}

static cudaError_t select_rows(Layout m,const float* all,int n,int64_t* out,
                               void* work,size_t bytes,cudaStream_t stream,bool stripe) {
    int span=m.local_span;
    if (m.lengths && (m.rank<0 || m.rank>=ranks || n!=(m.batch*m.steps+7)/8))
        return cudaErrorInvalidValue;
    auto size=cloudsllm_select_workspace(n,span);
    if (!size || bytes<size || !work || !all || !out) return cudaErrorInvalidValue;
    int tiles=((span+tile-1)/tile)*ranks;
    auto cursor=static_cast<Cursor*>(work);
    auto hist=reinterpret_cast<int*>(cursor+n);
    auto prefix=reinterpret_cast<Pair*>(hist+bins*n);
    Scratch tmp{cursor,hist,prefix,reinterpret_cast<unsigned*>(prefix+tiles*n),m,stripe};
    dim3 grid(tiles,n);
#ifdef CLOUDSLLM_SHORTLIST_TOPK
    // Strictly a prefill specialization. Reuse the stock mask space, including
    // the per-tile ranges, without changing the public workspace contract.
    if (m.lengths && m.batch==1 && (m.steps==2048 || m.steps==4096) &&
        span>=40960 && shortlist::fits(tiles))
        return shortlist::select(all,out,tmp,grid,stream);
#endif
    auto err=select_pass<21,11>(all,span,grid,tmp,stream);
    if (err!=cudaSuccess) return err;
    err=select_pass<10,11>(all,span,grid,tmp,stream);
    if (err!=cudaSuccess) return err;
    err=select_pass<0,10>(all,span,grid,tmp,stream);
    if (err!=cudaSuccess) return err;
    classify<<<grid,lanes,0,stream>>>(all,span,tmp);
    err=cudaGetLastError();
    if (err!=cudaSuccess) return err;
    offsets<<<n,lanes,0,stream>>>(tmp,tiles);
    err=cudaGetLastError();
    if (err!=cudaSuccess) return err;
    scatter<<<grid,lanes,0,stream>>>(tmp,span,out);
    return cudaGetLastError();
}
extern "C" cudaError_t cloudsllm_select_rows(Layout m,const float* all,int n,int64_t* out,
                                             void* work,size_t bytes,cudaStream_t stream) {
    return select_rows(m,all,n,out,work,bytes,stream,false);
}

cudaError_t select_stripe7(Layout m,const float* all,int n,int64_t* out,void* work,
                           size_t bytes,cudaStream_t stream) {
    if (!stripe7::shape(m.batch,m.steps,m.local_span*ranks) || !m.lengths)
        return cudaErrorInvalidValue;
    return select_rows(m,all,n,out,work,bytes,stream,true);
}
} // namespace cloudsllm::dcp
