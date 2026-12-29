// Internal to select.cu. A sampled bound only controls the amount of work.
// Never truncate the top-k: use full radix on a row whenever its retained
// count is outside [top_k,cap]. Both paths keep tile, lane and tie order.
namespace shortlist {
constexpr int nt = 512;
using Prefix = cub::BlockScan<int,nt>;
constexpr int cap=6144;
struct Candidate { unsigned key,id; };

__global__ void sample(const float* all,Scratch tmp) {
    // Every group of 1024 scores supplies 32 contiguous samples.
    // Seed the threshold low enough to retain ~3150 records on continuous data.
    int row=blockIdx.x, t=threadIdx.x,span=tmp.map.local_span;
    int width=min(span,width_for(tmp.map,int(tmp.map.rank*gridDim.x+row)));
    int groups=width/1024;
    __shared__ int hist[8192];
    __shared__ Prefix::TempStorage storage;
    for(int i=t;i<8192;i+=nt) hist[i]=0;
    __syncthreads();
    for(int i=t;i<groups*32*8;i+=nt){
        int g=i>>5, peer=g%8;
        int j=(g/8)*1024+((g*13+row*7)%32)*32+(i&31);
        unsigned k=ordered(all[(peer*gridDim.x+row)*size_t(span)+j]);
        atomicAdd(hist+(k>>19),1);
    }
    __syncthreads();
    int high=8191-t*16;
    int cnt=0, start;
    #pragma unroll
    for(int j=0;j<16;j++)cnt+=hist[high-j];
    Prefix(storage).ExclusiveSum(cnt,start);
    int rank=max(1,(groups*32*3150)/width);
    __shared__ int bucket,residual;
    if(!t) tmp.histogram[row]=0;
    if(!groups && !t)tmp.cursor[row]={0u,0u};
    if(start<rank && start+cnt>=rank){
        #pragma unroll
        for(int j=0;j<16;j++){
            int h=hist[high-j];
            if(start<rank && start+h>=rank){
                unsigned bound=unsigned(high-j)<<19;
                tmp.cursor[row]={bound,0u};
                bucket=high-j;
                residual=(start+h)*10>rank*14?rank-start:0;
            }
            start+=h;
        }
    }
    // Refine the sampled bin when keeping it would add over 40% slack.
    {
        __syncthreads();
        if(!groups || !residual)return;
        for(int i=t;i<4096;i+=nt)hist[i]=0;
        __syncthreads();
        for(int i=t;i<groups*32*8;i+=nt){
            int g=i>>5,peer=g%8;
            int j=(g/8)*1024+((g*13+row*7)%32)*32+(i&31);
            unsigned k=ordered(all[(peer*gridDim.x+row)*size_t(span)+j]);
            if(k>>19==unsigned(bucket))atomicAdd(hist+((k>>7)&4095),1);
        }
        __syncthreads();
        int h=4095-t*8,d[8],off[8];
        #pragma unroll
        for(int i=0;i<8;i++)d[i]=hist[h-i];
        Prefix(storage).ExclusiveSum(d,off);
        #pragma unroll
        for(int i=0;i<8;i++)if(off[i]<residual&&off[i]+d[i]>=residual)
            tmp.cursor[row]={(unsigned(bucket)<<19)|(unsigned(h-i)<<7),0u};
    }
}

// Reserve one region per tile, with stable lane-major order inside
// the tile. Assign neighboring blocks to different rows to avoid contending
// on the same atomic. Output regions are indexed by (row,tile), not time.
__global__ void tile_list(const float* all,Scratch tmp,Candidate* list){
    int row=(blockIdx.y+blockIdx.x*7)%gridDim.y,t=threadIdx.x;
    int x=blockIdx.x;
    int stride=tmp.map.local_span, per=gridDim.x/8;
    int peer=x/per, col=(x%per)*tile;
    int w=min(stride,width_for(tmp.map,int(tmp.map.rank*gridDim.y+row)))-col;
    auto data=all+size_t(peer*gridDim.y+row)*stride+col;
    auto regions=reinterpret_cast<Pair*>(tmp.mask);
    int flat=row*gridDim.x+x;
    if(w<=0){if(!t)regions[flat]={0,0};return;}
    unsigned cut=tmp.cursor[row].prefix;
    unsigned flags=0;
    // A bucket containing -inf can start below its ordered key.
    float low=cut<=ordered(-CUDART_INF_F) ? -CUDART_INF_F :
              __uint_as_float((cut&0x80000000u) ? cut^0x80000000u : ~cut);
    bool invalid=false;
    #pragma unroll
    for(int p=0;p<4;p++){
        int j=(p*lanes+t)*4;
        auto f=j<w?*reinterpret_cast<const float4*>(data+j):make_float4(0,0,0,0);
        float v[4]={f.x,f.y,f.z,f.w};
        #pragma unroll
        for(int k=0;k<4;k++){
            invalid|=!(v[k]<CUDART_INF_F);
            if(v[k]>=low && j<w) flags|=1u<<(p*4+k);
        }
    }
    if(invalid)__trap();
    using Scan=cub::BlockScan<int,lanes>;
    __shared__ Scan::TempStorage temp;
    __shared__ int start;
    int prefix,n;
    Scan(temp).ExclusiveSum(__popc(flags),prefix,n);
    if(!t){
        start=n?atomicAdd(tmp.histogram+row,n):0;
        regions[flat]={start,n};
    }
    __syncthreads();
    int at=start+prefix;
    // Retain the 16-bit membership mask, not all 16 keys in registers.
    // Reload only winners, normally still in L1. The count is never capped.
    while(flags && at<cap) {
        int i=__ffs(flags)-1;
        float v=data[(i/4*lanes+t)*4+i%4];
        list[row*cap+at++]={ordered(v),unsigned(t*16+i)};
        flags&=flags-1;
    }
}

// Use the same ordered key and 11/11/10 digits for full and compact rows.
template<int shift,int bits>
__device__ __forceinline__ void round_digit(
    const float* first, int stride, int width, int *hist,
    Prefix::TempStorage& storage, Cursor &cur) {
    constexpr int size=1<<bits, count=size/nt;
    int t=threadIdx.x;
    #pragma unroll
    for (int i=0; i<count; ++i) hist[t+i*nt]=0;
    __syncthreads();
    auto old=cur;
    #pragma unroll 1
    for (int peer=0;peer<ranks;++peer) {
        const auto* p = reinterpret_cast<const float4*>(first+size_t(peer)*stride);
        for (int i=t;i<width/4;i+=nt) {
            float4 f=p[i];
            float v[4]={f.x,f.y,f.z,f.w};
            #pragma unroll
            for (int j=0;j<4;++j) {
                unsigned key=ordered(v[j]);
                bool live=true;
                if constexpr(shift<21) live=(key>>(shift+bits))==old.prefix;
                // Width is 8-aligned, not necessarily a whole warp.
                auto mask=__activemask();
                unsigned active=__ballot_sync(mask,live);
                if (live) {
                    unsigned digit=(key>>shift)&(size-1);
                    if constexpr (shift==21) {
                        auto same=__match_any_sync(active,digit);
                        if ((t&31)==__ffs(same)-1) atomicAdd(hist+digit,__popc(same));
                    } else atomicAdd(hist+digit,1);
                }
            }
        }
    }
    __syncthreads();
    int high=size-1-t*count;
    int digits[count], prefix[count];
    #pragma unroll
    for (int i=0;i<count;++i) digits[i]=hist[high-i];
    Prefix(storage).ExclusiveSum(digits,prefix);
    __syncthreads();
    #pragma unroll
    for (int i=0;i<count;++i) {
        int remaining=int(old.needed)-prefix[i];
        if (remaining>0 && remaining<=digits[i])
            cur={(old.prefix<<bits)|unsigned(high-i),unsigned(remaining)};
    }
    __syncthreads();
}

template<int shift,int bits>
__device__ __forceinline__ void narrow(int count,const Candidate* list, int *hist,Prefix::TempStorage& storage,Cursor &cur){
    constexpr int size=1<<bits, r=size/nt;
    int t=threadIdx.x;
    auto old=cur;
    for(int j=t;j<size;j+=nt)hist[j]=0;
    __syncthreads();
    for(int j=t;j<count;j+=nt) {
        unsigned v=list[j].key;
        if constexpr(shift<21)if((v>>(shift+bits))!=old.prefix) continue;
        atomicAdd(hist+((v>>shift)&(size-1)),1);
    }
    __syncthreads();
    int high=size-1-t*r,counts[r],offset[r];
    #pragma unroll
    for(int j=0;j<r;j++)counts[j]=hist[high-j];
    Prefix(storage).ExclusiveSum(counts,offset);
    __syncthreads();
    #pragma unroll
    for(int j=0;j<r;j++){
        int need=int(old.needed)-offset[j];
        if(need>0 && need<=counts[j])cur={(old.prefix<<bits)|unsigned(high-j),unsigned(need)};
    }
    __syncthreads();
}
__global__ void resolve(const float* all,Scratch tmp,const Candidate* list){
    __shared__ Prefix::TempStorage storage;
    __shared__ Cursor cur;
    __shared__ int hist[bins];
    int row=blockIdx.x,t=threadIdx.x;
    int count=tmp.histogram[row];
    if(!t)cur={0u,top_k};
    __syncthreads();
    if(count<top_k || count>cap){
        int span=tmp.map.local_span, stride=span*gridDim.x;
        int width=min(span,width_for(tmp.map,int(tmp.map.rank*gridDim.x+row)));
        auto p=all+size_t(row)*span;
        round_digit<21,11>(p,stride,width,hist,storage,cur);
        round_digit<10,11>(p,stride,width,hist,storage,cur);
        round_digit<0,10>(p,stride,width,hist,storage,cur);
    }else{
        auto p=list+row*cap;
        narrow<21,11>(count,p,hist,storage,cur);
        narrow<10,11>(count,p,hist,storage,cur);
        narrow<0,10>(count,p,hist,storage,cur);
    }
    if(!t)tmp.cursor[row]=cur;
}

// Per-lane position -> original peer-local order within one 4096-key tile.
__device__ int column(unsigned id) {
    return (id>>4)*4+((id&15)>>2)*lanes*4+(id&3);
}

// Each warp counts or emits a small stable list. An incomplete
// shortlist triggers a full scan of that tile with the exact fallback cut.
template<bool Emit>
__global__ void filter_tiles(const float* all,Scratch tmp,const Candidate* list,int64_t* output,int tiles){
    int row=blockIdx.y, warp=threadIdx.x>>5,lane=threadIdx.x&31;
    int x=blockIdx.x*4+warp;
    int flat=row*tiles+x,per=tiles/ranks,span=tmp.map.local_span;
    int peer=x/per,col=x%per*tile;
    int base=peer*span+col;
    Cursor cur=tmp.cursor[row];
    Pair region=reinterpret_cast<const Pair*>(tmp.mask)[flat];
    int total=tmp.histogram[row];
    bool fallback=total<top_k||total>cap;
    int width=min(span,width_for(tmp.map,int(tmp.map.rank*gridDim.y+row)))-col;
    if(fallback)region={0,width>0?tile:0};
    auto data=all+size_t(peer*gridDim.y+row)*span+col;
    auto p=list+row*cap+region.above;
    int a=0,e=0;
    if constexpr(Emit){
        Pair offset=tmp.offsets[flat];
        a=offset.above;e=offset.equal;
    }
    auto out=output+row*top_k;
    int strict=top_k-int(cur.needed);
    for(int j=0;j<region.equal;j+=32){
        int i=j+lane;
        unsigned id=unsigned(i),key=0u;
        if(fallback){
            int index=column(id);
            if(index<width)key=ordered(data[index]);
        }else if(i<region.equal){
            Candidate c=p[i];id=c.id;key=c.key;
        }
        unsigned am=__ballot_sync(~0u,key>cur.prefix);
        unsigned em=__ballot_sync(~0u,key==cur.prefix);
        if constexpr(Emit){
            unsigned earlier=(1u<<lane)-1u;
            int idx=base+column(id);
            if(key>cur.prefix)out[a+__popc(am&earlier)]=idx;
            int tied=e+__popc(em&earlier);
            if(key==cur.prefix && tied<int(cur.needed))
                out[strict+tied]=cur.prefix==ordered(-CUDART_INF_F)?-1:idx;
        }
        a+=__popc(am);e+=__popc(em);
    }
    if constexpr(!Emit)if(!lane)tmp.offsets[flat]={a,e};
}

constexpr bool fits(int tiles) {
    return tiles*sizeof(Pair)+cap*sizeof(Candidate)<=tiles*lanes*sizeof(unsigned);
}

cudaError_t select(const float* all,int64_t* out,Scratch tmp,dim3 grid,cudaStream_t stream) {
    const int tiles=grid.x, n=grid.y;
    // mask region: [n,tiles] (base,count) followed by [n,cap] (key,local id).
    auto regions=reinterpret_cast<Pair*>(tmp.mask);
    auto list=reinterpret_cast<Candidate*>(regions+n*tiles);
    dim3 compressed(tiles/4,n); // ranks=8, four warps per block
    sample<<<n,nt,0,stream>>>(all,tmp);
    auto err=cudaGetLastError();
    if(err!=cudaSuccess) return err;
    tile_list<<<grid,lanes,0,stream>>>(all,tmp,list);
    err=cudaGetLastError();
    if(err!=cudaSuccess) return err;
    resolve<<<n,nt,0,stream>>>(all,tmp,list);
    err=cudaGetLastError();
    if(err!=cudaSuccess) return err;
    filter_tiles<false><<<compressed,128,0,stream>>>(all,tmp,list,out,tiles);
    err=cudaGetLastError();
    if(err!=cudaSuccess) return err;
    offsets<<<n,lanes,0,stream>>>(tmp,tiles);
    err=cudaGetLastError();
    if(err!=cudaSuccess) return err;
    filter_tiles<true><<<compressed,128,0,stream>>>(all,tmp,list,out,tiles);
    return cudaGetLastError();
}
} // namespace shortlist
