// Internal to select.cu. Include after index3_pick.cuh for its exact full-row
// fallback and the stable digit, mask and lane-order helpers.
namespace adaptive {
using shortlist::nt;
using shortlist::Prefix;
constexpr int cap=7168, passes=cap/nt;
static_assert(lanes==256 && nt==512 && tile==4096);

struct List {
    int *size;
    int2 *segment;
    uint2 *pairs;
    __device__ List(Scratch s,int n,int row,int parts) {
        size=s.histogram+row;
        auto headers=reinterpret_cast<int2*>(s.histogram+n);
        segment=headers+row*parts;
        pairs=reinterpret_cast<uint2*>(headers+n*parts)+row*cap;
    }
};
static_assert(sizeof(Cursor)+4+128*sizeof(int2)+cap*sizeof(uint2)<=index3_scratch);

// A coarse half bucket is only a proposal. Sample every 16th strip,
// splitting each *complete* group across the eight temporal shards.
__global__ void guess(const float* scores,Scratch s) {
    __shared__ int hist[2048];
    __shared__ Prefix::TempStorage storage;
    int row=blockIdx.x,t=threadIdx.x,span=s.map.local_span;
    int width=min(span,width_for(s.map,int(s.map.rank*gridDim.x+row)));
    if(!t)s.histogram[row]=0;
    if(width<=cap/ranks) {
        if(!t)s.cursor[row]={__float_as_uint(-CUDART_INF_F),0};
        return;
    }
    constexpr int unit=512,strip=32;
    int groups=width/unit;
    #pragma unroll
    for(int i=0;i<4;i++)hist[t+i*nt]=0;
    __syncthreads();
    #pragma unroll 1
    for(int i=t*4;i<groups*ranks*strip;i+=nt*4) {
        int g=i/strip,peer=g%ranks;
        int col=(g/ranks)*unit+((g*13+row*7)&15)*strip+i%strip;
        float4 f=*reinterpret_cast<const float4*>(scores+(peer*gridDim.x+row)*size_t(span)+col);
        float values[4]={f.x,f.y,f.z,f.w};
        #pragma unroll
        for(int j=0;j<4;j++) {
            unsigned h=__half_as_ushort(__float2half_rd(values[j]));
            unsigned bin=(h^((h&32768u)?65535u:32768u))>>5;
            atomicAdd(hist+bin,1);
        }
    }
    __syncthreads();
    int high=2047-t*4,d[4],prev;
    #pragma unroll
    for(int i=0;i<4;i++)d[i]=hist[high-i];
    Prefix(storage).ExclusiveSum(d[0]+d[1]+d[2]+d[3],prev);
    int kth=max(1,groups*strip*3160/width);
    #pragma unroll
    for(int j=0;j<4;j++) {
        if(prev<kth && prev+d[j]>=kth) {
            unsigned val=max(1023u,unsigned(high-j)<<5);
            unsigned bits=val^((val&32768u)?32768u:65535u);
            float cut=__half2float(__ushort_as_half((unsigned short)bits));
            s.cursor[row]={__float_as_uint(cut),0};
        }
        prev+=d[j];
    }
}

// Reserve per row rather than fixed slots in each temporal segment.
// Physical blocks may arrive in any order, but keep the segment descriptors.
__global__ void compress(const float* scores,Scratch s) {
    int seg=blockIdx.x,t=threadIdx.x,row=blockIdx.y,n=gridDim.y;
    row=(row+seg*7)&(n-1);
    int span=s.map.local_span,per=gridDim.x/ranks;
    int peer=seg/per,base=(seg%per)*tile;
    int width=min(span,width_for(s.map,s.map.rank*n+row))-base;
    auto data=scores+size_t(peer*n+row)*span+base;
    List list(s,n,row,gridDim.x);
    float cut=__uint_as_float(s.cursor[row].prefix);
    __shared__ float4 cache[tile/4];
    unsigned mask=0;
    bool bad=false;
    #pragma unroll
    for(int j=0;j<4;j++) {
        int k=(j*lanes+t)*4;
        if(k<width) {
            float4 f=*reinterpret_cast<const float4*>(data+k);
            mask|=segmented::membership(f,cut,bad)<<(4*j);
            cache[k/4]=f;
        }
    }
    if(bad)__trap();
    using Scan=cub::BlockScan<int,lanes>;
    __shared__ Scan::TempStorage temp;
    __shared__ int where;
    int pref,count;
    Scan(temp).ExclusiveSum(__popc(mask),pref,count);
    if(!t) {
        where=count?atomicAdd(list.size,count):0;
        list.segment[seg]=make_int2(where,count);
    }
    __syncthreads();
    if(where+count>cap)return;
    int pos=where+pref;
    while(mask) {
        int bit=__ffs(mask)-1;
        int col=(bit/4*lanes+t)*4+(bit&3);
        float f=reinterpret_cast<const float*>(cache)[col];
        list.pairs[pos++]=make_uint2(ordered(f),peer*span+base+col);
        mask&=mask-1;
    }
}

__global__ __launch_bounds__(nt,2) void resolve(const float* scores,Scratch s,
                                                int64_t* out,int parts) {
    int row=blockIdx.x,t=threadIdx.x;
    List list(s,gridDim.x,row,parts);
    auto dst=out+row*top_k;
    __shared__ Prefix::TempStorage storage;
    __shared__ Cursor cur;
    __shared__ int hist[bins];
    int total=*list.size;
    if(!t) {
        cur={0u,top_k};
        s.cursor[row].needed=total<top_k||total>cap;
    }
    __syncthreads();
    if(total<top_k || total>cap) {
        segmented::full(scores,s,dst,row,hist,storage,cur);
        return;
    }
    // Restore original order once, on chip. Scan scratch contains only
    // descriptors here; histogram is idle until all data is in registers.
    extern __shared__ uint2 panel[];
    int2 part=t<parts?list.segment[t]:make_int2(0,0);
    int target;
    Prefix(storage).ExclusiveSum(part.y,target);
    if(t<parts) {
        hist[t]=part.x;
        hist[128+t]=part.y;
        hist[256+t]=target;
    }
    __syncthreads();
    for(int seg=t/32;seg<parts;seg+=nt/32) {
        int from=hist[seg],count=hist[128+seg],base=hist[256+seg];
        for(int i=t%32;i<count;i+=32)panel[base+i]=list.pairs[from+i];
    }
    __syncthreads();
    unsigned keys[passes],ids[passes];
    #pragma unroll
    for(int j=0;j<passes;j++) {
        int i=j*nt+t;
        uint2 item=i<total?panel[i]:make_uint2(0,0);
        keys[j]=item.x;
        ids[j]=item.y;
    }
    segmented::digit<21,11>(keys,hist,cur);
    segmented::digit<10,11>(keys,hist,cur);
    segmented::digit<0,10>(keys,hist,cur);
    unsigned a[passes],e[passes];
    #pragma unroll
    for(int j=0;j<passes;j++) {
        a[j]=__ballot_sync(~0u,keys[j]>cur.prefix);
        e[j]=__ballot_sync(~0u,keys[j]==cur.prefix);
        if(!(t&31))hist[(j*nt+t)>>5]=__popc(a[j])+(__popc(e[j])<<16);
    }
    __syncthreads();
    int pref;
    Prefix(storage).ExclusiveSum(t<cap/32?hist[t]:0,pref);
    if(t<cap/32)hist[t]=pref;
    __syncthreads();
    unsigned prior=(1u<<(t&31))-1u;
    #pragma unroll
    for(int j=0;j<passes;j++) {
        int i=j*nt+t;
        if(keys[j]<cur.prefix)continue;
        int offset=hist[i/32];
        if(keys[j]>cur.prefix)dst[(offset&65535)+__popc(a[j]&prior)]=ids[j];
        else {
            int pos=(offset>>16)+__popc(e[j]&prior);
            if(pos<int(cur.needed))
                dst[top_k-cur.needed+pos]=cur.prefix==ordered(-CUDART_INF_F)?int64_t(-1):int64_t(ids[j]);
        }
    }
}

cudaError_t select(const float* scores,int64_t* ids,Scratch s,int n,cudaStream_t stream) {
    int parts=ranks*((s.map.local_span+tile-1)/tile);
    constexpr int bytes=cap*sizeof(uint2);
    static auto ok=cudaFuncSetAttribute(resolve,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(ok!=cudaSuccess)return ok;
    guess<<<n,nt,0,stream>>>(scores,s);
    auto rc=cudaGetLastError();
    if(rc!=cudaSuccess)return rc;
    compress<<<dim3(parts,n),lanes,0,stream>>>(scores,s);
    rc=cudaGetLastError();
    if(rc!=cudaSuccess)return rc;
    resolve<<<n,nt,bytes,stream>>>(scores,s,ids,parts);
    return cudaGetLastError();
}
} // namespace adaptive
static_assert(adaptive::cap==index4_cap);
