#include "cloudsllm/select.cuh"
#include <cub/block/block_scan.cuh>
#include <math_constants.h>

namespace cloudsllm::dcp {
namespace {
constexpr int lanes=256, per_lane=16, tile=lanes*per_lane;
constexpr int bins=2048;
static_assert(ranks==8 && top_k==2048 && tile==4096);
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
};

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
    __device__ Slice(const float* scores,int span) {
        int per=gridDim.x/ranks;
        int peer=blockIdx.x/per, first=(blockIdx.x%per)*tile;
        width=min(tile,span-first);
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
    Slice input(all,span);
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
    Slice input(all,span);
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
    auto cursor=tmp.cursor[row];
    auto mask=tmp.mask[flat*lanes+t];
    auto offset=tmp.offsets[flat];
    int strict=top_k-int(cursor.needed);
    unsigned a=mask&65535u,e=mask>>16;
    Pair pos;
    Scan(temp).ExclusiveScan(Pair{__popc(a),__popc(e)},pos,Pair{0,0},Sum{});
    int p=offset.above+pos.above,q=offset.equal+pos.equal;
    int per=gridDim.x/ranks;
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
} // namespace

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
    auto size=cloudsllm_select_workspace(n,span);
    if (!size || bytes<size || !work || !all || !out) return cudaErrorInvalidValue;
    int tiles=((span+tile-1)/tile)*ranks;
    auto cursor=static_cast<Cursor*>(work);
    auto hist=reinterpret_cast<int*>(cursor+n);
    auto prefix=reinterpret_cast<Pair*>(hist+bins*n);
    Scratch tmp{cursor,hist,prefix,reinterpret_cast<unsigned*>(prefix+tiles*n)};
    dim3 grid(tiles,n);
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
} // namespace cloudsllm::dcp
