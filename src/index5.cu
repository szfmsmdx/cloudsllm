// Compile only the device implementation supplied by the installed DeepGEMM
// headers. No Torch extension, Python callback, JIT or launch metadata.
#include "index3.cuh"
#include <cuda.h>
#include <deep_gemm/impls/sm100_mqa_logits.cuh>

namespace cloudsllm::dcp {
namespace fp5 {
constexpr unsigned grid=148, queries=4, split=256, qs=3, ks=5;
static_assert(ranks==8 && num_heads==32 && index_dim==128);
using Storage=deep_gemm::layout::MQALogitsSharedStorage<
    num_heads,index_dim,false,queries,split,qs,ks,3,cutlass::float_e4m3_t,float>;
static_assert(sizeof(Storage)<=227*1024);
static_assert(size_t(grid)*(index3_max_span/split)*(index3_max_steps/ranks/queries)<(1u<<31));

// Each SM owns an interval of the flat [owner, query group, key split]
// grid. A group always belongs to one key owner. Its actual query data
// comes from the same local [n,32,128] panel for all eight owners.
struct Tasks {
    static constexpr bool kIsPaged=false,kHasPartialBlock=false;
    uint32_t n,stride,parts,start,stop,group,prefix,offset;

    CUTLASS_DEVICE Tasks(uint32_t sm,const Layout& m):
            n(m.steps/ranks),stride(m.local_span),parts(stride/split),
            prefix(m.lengths[0]+m.rank*n),offset(0) {
        uint32_t count=ranks*n/queries*parts;
        start=sm*count/grid;
        stop=(sm+1)*count/grid;
        group=start/parts;
    }

    template <bool Bounds=false>
    CUTLASS_DEVICE bool next_q_block(uint32_t& block,uint32_t& base,uint32_t& count,
                                     uint32_t* lo=nullptr,uint32_t* hi=nullptr) {
        if(start==stop)return false;
        block=group++;
        uint32_t owner=(block*queries)/n;
        uint32_t local=start-block*parts;
        offset=owner*stride;
        base=offset+local*split;
        count=cute::min(stop-start,parts-local);
        start+=count;
        if constexpr(Bounds) {
            // Global position ranks*k+owner participates iff it is at
            // most prefix+q. Convert this into an exclusive local bound.
            uint32_t q=get_q_tma_token_base(block);
            #pragma unroll
            for(unsigned j=0;j<queries;++j) {
                lo[j]=0;
                hi[j]=(prefix+q+j+ranks-owner)/ranks;
            }
        }
        return true;
    }
    CUTLASS_DEVICE uint32_t get_q_tma_token_base(uint32_t block) const {
        return (block*queries)&(n-1); // n in {256,512,1024,2048}
    }
    CUTLASS_DEVICE static uint32_t get_kv_tma_offset(uint32_t base,uint32_t idx) {
        return base+idx*split;
    }
    CUTLASS_DEVICE static uint32_t get_logits_row(uint32_t block,uint32_t q) {
        return block*queries+q;
    }
    CUTLASS_DEVICE uint32_t get_logits_col(uint32_t base,uint32_t idx,uint32_t tid) const {
        return base-offset+idx*split+tid;
    }
    // kCleanLogits masks each computed entry. There are no uncomputed
    // columns: all splits including wholly masked ones are visited.
    CUTLASS_DEVICE Tasks make_cleaner(uint32_t) const {
        Tasks empty=*this;
        empty.stop=empty.start;
        return empty;
    }
};

struct Maps { CUtensorMap q,k,s,w; };
__global__ __launch_bounds__(384,1)
void score(Layout m,float* out,const __grid_constant__ Maps maps) {
    const auto tasks=[&](uint32_t sm){return Tasks(sm,m);};
    deep_gemm::sm100_mqa_logits_core_impl<
        num_heads,index_dim,false,false,true,queries,split,qs,ks,grid,
        128,256,cutlass::float_e4m3_t,float,float>(
            m.local_span,out,maps.q,maps.w,maps.k,maps.s,maps.w,tasks);
}

inline CUresult encode(CUtensorMap* map,const void* ptr,unsigned x,unsigned y,
                       unsigned bx,unsigned by,bool fp8) {
    const cuuint64_t dims[]={x,y},pitch[]={x*(fp8?1u:4u)};
    const cuuint32_t box[]={bx,by},step[]={1,1};
    return cuTensorMapEncodeTiled(map,fp8?CU_TENSOR_MAP_DATA_TYPE_UINT8:
                                          CU_TENSOR_MAP_DATA_TYPE_FLOAT32,2,
        const_cast<void*>(ptr),dims,pitch,box,step,CU_TENSOR_MAP_INTERLEAVE_NONE,
        fp8?CU_TENSOR_MAP_SWIZZLE_128B:CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
} // namespace fp5

extern "C" cudaError_t index5_score(Layout m,const uint8_t* q,const float* w,
                                   const uint8_t* panel,float* out,cudaStream_t st) {
    using namespace fp5;
    if(!index5_panel(m) || !q || !w || !panel || !out)return cudaErrorInvalidValue;
    unsigned n=m.steps/ranks,keys=m.local_span*ranks;
    Maps maps;
    if(encode(&maps.q,q,index_dim,n*num_heads,index_dim,queries*num_heads,true)!=CUDA_SUCCESS ||
       encode(&maps.k,panel,index_dim,keys,index_dim,split,true)!=CUDA_SUCCESS ||
       encode(&maps.s,panel+keys*index_dim,keys,1,split,1,false)!=CUDA_SUCCESS ||
       encode(&maps.w,w,num_heads,n,num_heads,queries,false)!=CUDA_SUCCESS)return cudaErrorInvalidValue;
    static auto ok=cudaFuncSetAttribute(fp5::score,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(Storage));
    if(ok!=cudaSuccess)return ok;
    fp5::score<<<grid,384,sizeof(Storage),st>>>(m,out,maps);
    return cudaGetLastError();
}
} // namespace cloudsllm::dcp
