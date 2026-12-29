// Prefill panels. Each segment has its own disjoint
// candidate interval *in the final stable order*. The sample affects work
// only: on a missed bound or any segment overflow use the full exact row.
namespace segmented {
using shortlist::nt;
using shortlist::Prefix;
static_assert(nt==2*lanes);
template<int Parts>
struct ScratchView {
    static_assert(Parts==1 || Parts==4 || Parts==10);
    // A segment contains 4096 values and optionally the final <=512.
    static constexpr int segs=ranks*Parts, slots=Parts==1?512:(Parts==4?192:96);
    static constexpr int cap=segs*slots, passes=cap/nt;
    using Id=std::conditional_t<Parts==1,unsigned short,unsigned>;
    static constexpr int bytes=(1+segs)*4+cap*(4+sizeof(Id));
    static_assert(cap%nt==0 && slots%32==0);
    static_assert(bytes+sizeof(Cursor)<=index3_scratch);
    int* count;
    unsigned* keys;
    Id* ids;
    uint2* pair;
    __device__ ScratchView(Scratch tmp,int n,int row) {
        int* base=tmp.histogram+n;
        count=base+row*segs;
        auto k=reinterpret_cast<unsigned*>(base+n*segs);
        keys=k+row*cap;
        ids=reinterpret_cast<Id*>(k+n*cap)+row*cap;
        if constexpr(Parts>1)pair=reinterpret_cast<uint2*>(k)+row*cap;
    }
    __device__ __forceinline__ void put(int i,unsigned key,unsigned id) {
        if constexpr(Parts>1)pair[i]=make_uint2(key,id);
        else { keys[i]=key; ids[i]=id; }
    }
    __device__ __forceinline__ uint2 get(int i) const {
        if constexpr(Parts>1)return pair[i];
        else return make_uint2(keys[i],ids[i]);
    }
};

// A coarse bucket from a fraction of the row is only a lower-bound
// proposal. All surviving scores are compared in their original FP32.
template<int Parts>
__global__ void guess(const float* scores,Scratch tmp) {
    constexpr int unit=Parts==1?512:1024;
    constexpr int target=Parts==1?2820:3100;
    constexpr int strip=Parts==1?32:64;
    __shared__ int hist[2048];
    __shared__ Prefix::TempStorage storage;
    int row=blockIdx.x,t=threadIdx.x,span=tmp.map.local_span;
    int width=min(span,width_for(tmp.map,int(tmp.map.rank*gridDim.x+row)));
    int groups=width/unit;
    #pragma unroll
    for(int i=0;i<4;i++) hist[t+i*nt]=0;
    __syncthreads();
    // For 128K / 320K estimate the cutoff rank with 8192 / 20480 samples per
    // full row. Keep the exact membership and fallback checks unchanged.
    #pragma unroll
    for(int part=0;part<(Parts==10?10:(strip==64?4:2));part++) {
        int i=4*(part*nt+t);
        if(i>=groups*ranks*strip)continue;
        int g=i/strip,peer=g%ranks;
        int col=(g/ranks)*unit+((g*13+row*7)%(unit/strip))*strip+i%strip;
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
    int rank=max(1,groups*strip*target/width);
    if(!groups && !t)tmp.cursor[row]={__float_as_uint(-CUDART_INF_F),0};
    #pragma unroll
    for(int j=0;j<4;j++) {
        if(prev<rank && prev+d[j]>=rank) {
            unsigned val=max(1023u,unsigned(high-j)<<5); // -inf
            unsigned bits=val^((val&32768u)?32768u:65535u);
            float cut=__half2float(__ushort_as_half((unsigned short)bits));
            tmp.cursor[row]={__float_as_uint(cut),0};
        }
        prev+=d[j];
    }
}

__device__ __forceinline__ unsigned membership(float4 f,float cut,bool &bad) {
    bad|=!(f.x<CUDART_INF_F && f.y<CUDART_INF_F &&
           f.z<CUDART_INF_F && f.w<CUDART_INF_F);
    return (f.x>=cut)|((f.y>=cut)<<1)|((f.z>=cut)<<2)|((f.w>=cut)<<3);
}

template<int Parts>
__global__ void compress(const float* scores,Scratch tmp) {
    using S=ScratchView<Parts>;
    int seg=blockIdx.x,t=threadIdx.x,row=blockIdx.y,n=gridDim.y;
    row=(row+seg*7)&(n-1);
    int peer=seg/Parts,base=(seg%Parts)*tile,span=tmp.map.local_span;
    int width=min(span,width_for(tmp.map,tmp.map.rank*n+row))-base;
    auto p=scores+size_t(peer*n+row)*span+base;
    S s(tmp,n,row);
    float cut=__uint_as_float(tmp.cursor[row].prefix);
    __shared__ float4 cache[tile/4];
    unsigned a=0,b=0;
    bool bad=false;
    #pragma unroll
    for(int j=0;j<4;j++) {
        int k=(j*lanes+t)*4;
        if(k<width) {
            float4 f=*reinterpret_cast<const float4*>(p+k);
            a|=membership(f,cut,bad)<<(4*j);
            cache[k/4]=f;
        }
    }
    if(seg%Parts==Parts-1 && tile+t*4<width)
        b=membership(*reinterpret_cast<const float4*>(p+tile+t*4),cut,bad);
    if(bad)__trap();
    using Scan=cub::BlockScan<int,lanes>;
    __shared__ Scan::TempStorage tmp_scan;
    int pref,total;
    Scan(tmp_scan).ExclusiveSum(__popc(a)+(__popc(b)<<16),pref,total);
    int count=(total&65535)+(total>>16);
    if(!t)s.count[seg]=count;
    // A partially written segment can never be consumed.
    if(count>S::slots)return;
    int at=seg*S::slots+(pref&65535);
    while(a) {
        int bit=__ffs(a)-1;
        int index=(bit/4*lanes+t)*4+(bit&3);
        float x=reinterpret_cast<const float*>(cache)[index];
        s.put(at++,ordered(x),peer*span+base+index);
        a&=a-1;
    }
    int tail=seg*S::slots+(total&65535)+(pref>>16);
    while(b) {
        int index=tile+t*4+__ffs(b)-1;
        s.put(tail++,ordered(p[index]),peer*span+base+index);
        b&=b-1;
    }
}

// Dense equal maxima can overflow every segment. If the first tile
// consists entirely of the global maximum, the stock tie order is already
// known. Check every remaining delivered score once; no assumption about
// subsequent values (-inf, holes, or discontiguous equal maxima).
__device__ __forceinline__ bool plateau(const float* first,int width,int stride,int64_t* dst) {
    if(width<tile)return false;
    int t=threadIdx.x;
    float value=*first;
    bool flat=true;
    #pragma unroll
    for(int j=0;j<tile/(nt*4);j++) {
        auto f=reinterpret_cast<const float4*>(first)[j*nt+t];
        flat&=f.x==value && f.y==value && f.z==value && f.w==value;
    }
    if(!__syncthreads_and(flat))return false;
    float high=value;
    #pragma unroll 1
    for(int peer=0;peer<ranks;peer++) {
        auto p=reinterpret_cast<const float4*>(first+size_t(peer)*stride);
        #pragma unroll 4
        for(int j=t+(peer?0:tile/4);j<width/4;j+=nt) {
            auto f=p[j];
            high=fmaxf(high,fmaxf(fmaxf(f.x,f.y),fmaxf(f.z,f.w)));
        }
    }
    if(__syncthreads_or(high>value))return false;
    #pragma unroll
    for(int j=0;j<top_k/nt;j++)
        dst[j*nt+t]=value==-CUDART_INF_F?-1:shortlist::column(j*nt+t);
    return true;
}

// Full-row fallback. Two adjacent tiles per CTA iteration. Combine strictly
// larger and equal counts in a Pair, so a long run of ties cannot carry.
__device__ void full(const float* scores,Scratch tmp,int64_t* dst,int row,
                     int* hist,Prefix::TempStorage& storage,Cursor &cur) {
    int t=threadIdx.x,n=gridDim.x,span=tmp.map.local_span;
    int width=min(span,width_for(tmp.map,tmp.map.rank*n+row));
    auto first=scores+size_t(row)*span;
    int stride=n*span;
    if(plateau(first,width,stride,dst))return;
    shortlist::round_digit<21,11>(first,stride,width,hist,storage,cur);
    shortlist::round_digit<10,11>(first,stride,width,hist,storage,cur);
    shortlist::round_digit<0,10>(first,stride,width,hist,storage,cur);
    using Scan=cub::BlockScan<Pair,nt>;
    __shared__ Scan::TempStorage parts;
    Pair start{0,0};
    int per=(span+tile-1)/tile;
    for(int chunk=0;chunk<ranks*per;chunk+=2) {
        int segment=chunk+t/lanes,peer=segment/per,col=(segment%per)*tile;
        auto data=first+peer*stride+col;
        unsigned above=0,equal=0;
        #pragma unroll
        for(int j=0;j<4;j++) {
            int k=(j*lanes+t%lanes)*4;
            if(k+col>=width)continue;
            auto f=*reinterpret_cast<const float4*>(data+k);
            float v[4]={f.x,f.y,f.z,f.w};
            #pragma unroll
            for(int z=0;z<4;z++) {
                unsigned key=ordered(v[z]);
                if(key>cur.prefix)above|=1u<<(4*j+z);
                if(key==cur.prefix)equal|=1u<<(4*j+z);
            }
        }
        Pair pos,total;
        Scan(parts).ExclusiveScan(Pair{__popc(above),__popc(equal)},pos,Pair{0,0},Sum{},total);
        __syncthreads();
        int p=start.above+pos.above,q=start.equal+pos.equal;
        start=Sum{}(start,total);
        int base=peer*span+col+t%lanes*4;
        while(above) {
            int bit=__ffs(above)-1;
            dst[p++]=base+bit/4*lanes*4+bit%4;
            above&=above-1;
        }
        while(equal && q<int(cur.needed)) {
            int bit=__ffs(equal)-1;
            dst[top_k-cur.needed+q++]=cur.prefix==ordered(-CUDART_INF_F)?-1:
                base+bit/4*lanes*4+bit%4;
            equal&=equal-1;
        }
    }
}

template<int shift,int bits,int N>
__device__ __forceinline__ void digit(unsigned (&keys)[N],int *hist,
                                     Cursor &cur) {
    constexpr int size=1<<bits,each=size/nt;
    int t=threadIdx.x;
    auto old=cur;
    #pragma unroll
    for(int j=0;j<each;j++)hist[j*nt+t]=0;
    __syncthreads();
    #pragma unroll
    for(int j=0;j<N;j++) {
        unsigned key=keys[j];
        if constexpr(shift==21) {
            if(key)atomicAdd(hist+(key>>21),1);
        } else {
            if((key>>(shift+bits))==old.prefix && key)
                atomicAdd(hist+((key>>shift)&(size-1)),1);
        }
    }
    __syncthreads();
    int high=size-1-t*each,counts[each],prefix;
    int sum=0;
    #pragma unroll
    for(int j=0;j<each;j++)sum+=(counts[j]=hist[high-j]);
    // Only one warp ever contains rank K. Eliminate cross-warp
    // broadcast of every lane's prefix at each digit.
    __shared__ int warp_totals[nt/32];
    int lane=t&31,warp=t>>5;
    int all=__reduce_add_sync(~0u,sum);
    if(!lane)warp_totals[warp]=all;
    __syncthreads();
    int prev=__reduce_add_sync(~0u,lane<warp?warp_totals[lane]:0);
    if(prev<int(old.needed) && prev+all>=int(old.needed)) {
        int scan=sum;
        #pragma unroll
        for(int d=1;d<32;d<<=1) {
            int v=__shfl_up_sync(~0u,scan,d);
            if(lane>=d)scan+=v;
        }
        prefix=prev+scan-sum;
    } else prefix=int(old.needed);
    #pragma unroll
    for(int j=0;j<each;j++) {
        int need=int(old.needed)-prefix;
        if(need>0 && need<=counts[j])
            cur={(old.prefix<<bits)|unsigned(high-j),unsigned(need)};
        prefix+=counts[j];
    }
    __syncthreads();
}

template<int Parts>
__global__ __launch_bounds__(nt,2) void resolve(const float* scores,Scratch tmp,int64_t* out) {
    using S=ScratchView<Parts>;
    int row=blockIdx.x,t=threadIdx.x;
    S s(tmp,gridDim.x,row);
    auto dst=out+row*top_k;
    __shared__ Prefix::TempStorage storage;
    __shared__ Cursor cur;
    __shared__ int hist[bins],bad;
    __shared__ int lengths[S::segs];
    // One warp validates the segment lengths. Failure does not truncate.
    if(t<32) {
        int sum=0,spill=0;
        #pragma unroll
        for(int z=0;z<(S::segs+31)/32;z++) {
            int i=t+z*32;
            if(i>=S::segs)continue;
            int count=s.count[i];
            lengths[i]=count;
            sum+=count;
            spill|=count>S::slots;
        }
        int total=__reduce_add_sync(~0u,sum);
        unsigned overflow=__ballot_sync(~0u,spill);
        if(!t) {
            bad=overflow||total<top_k;
            tmp.histogram[row]=total;
            tmp.cursor[row].needed=bad;
            cur={0u,top_k};
        }
    }
    __syncthreads();
    if(bad) {
        full(scores,tmp,dst,row,hist,storage,cur);
        return;
    }
    unsigned keys[S::passes],ids[S::passes];
    #pragma unroll
    for(int j=0;j<S::passes;j++) {
        int i=j*nt+t;
        uint2 item=i%S::slots<lengths[i/S::slots]?s.get(i):make_uint2(0,0);
        keys[j]=item.x;
        ids[j]=item.y;
    }
    digit<21,11>(keys,hist,cur);
    digit<10,11>(keys,hist,cur);
    digit<0,10>(keys,hist,cur);
    // Mask the survivors, then scan one packed counter per warp. All
    // segments are already in stable (peer, tile, lane, bit) order.
    unsigned a[S::passes],e[S::passes];
    #pragma unroll
    for(int j=0;j<S::passes;j++) {
        a[j]=__ballot_sync(~0u,keys[j]>cur.prefix);
        e[j]=__ballot_sync(~0u,keys[j]==cur.prefix);
        if(!(t&31)) hist[(j*nt+t)>>5]=__popc(a[j])+(__popc(e[j])<<16);
    }
    __syncthreads();
    int prefix;
    Prefix(storage).ExclusiveSum(t<S::cap/32?hist[t]:0,prefix);
    if(t<S::cap/32)hist[t]=prefix;
    __syncthreads();
    unsigned prior=(1u<<(t&31))-1u;
    #pragma unroll
    for(int j=0;j<S::passes;j++) {
        int i=j*nt+t;
        if(keys[j]<cur.prefix)continue;
        int offset=hist[i/32];
        int64_t id=ids[j];
        if(keys[j]>cur.prefix)
            dst[(offset&65535)+__popc(a[j]&prior)]=id;
        else {
            int pos=(offset>>16)+__popc(e[j]&prior);
            if(pos<int(cur.needed))
                dst[top_k-cur.needed+pos]=cur.prefix==ordered(-CUDART_INF_F)?int64_t(-1):id;
        }
    }
}

template<int Parts>
cudaError_t select(const float* all,int64_t* out,Scratch tmp,int n,cudaStream_t stream) {
    guess<Parts><<<n,nt,0,stream>>>(all,tmp);
    auto rc=cudaGetLastError();
    if(rc!=cudaSuccess)return rc;
    compress<Parts><<<dim3(ScratchView<Parts>::segs,n),lanes,0,stream>>>(all,tmp);
    rc=cudaGetLastError();
    if(rc!=cudaSuccess)return rc;
    resolve<Parts><<<n,nt,0,stream>>>(all,tmp,out);
    return cudaGetLastError();
}
} // namespace segmented
