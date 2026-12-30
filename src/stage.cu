#include "cloudsllm/stage.cuh"

namespace cloudsllm::dcp {
namespace {
template<bool Load>
__global__ void move_pages(uint8_t* values,bf* keys,int rows,const PageCopy* moves) {
    auto op=moves[blockIdx.x];
    int layer=blockIdx.y;
    if (!op.host || op.frame<0 || op.frame>=rows/8) __trap();
    auto host=reinterpret_cast<uint4*>(op.host+layer*layer_bytes);
    size_t start=size_t(layer)*rows+op.frame*8;
    auto kv=reinterpret_cast<uint4*>(values+start*kv_dim);
    auto index=reinterpret_cast<uint4*>(keys+start*index_dim);
    constexpr int split=8*kv_dim/16;
    for (int i=threadIdx.x;i<layer_bytes/16;i+=blockDim.x) {
        auto dst=i<split?kv+i:index+(i-split);
        if constexpr (Load) *dst=host[i];
        else host[i]=*dst;
    }
}
} // namespace
extern "C" cudaError_t cloudsllm_stage(uint8_t* values,bf* keys,int rows,int layers,
                                      const PageCopy* moves,int count,bool load,
                                      cudaStream_t stream) {
    if (!values || !keys || !moves || rows<8 || rows%8 || layers<1 || layers>24 ||
        count<1 || count>rows/8) return cudaErrorInvalidValue;
    if (load) move_pages<true><<<dim3(count,layers),256,0,stream>>>(values,keys,rows,moves);
    else move_pages<false><<<dim3(count,layers),256,0,stream>>>(values,keys,rows,moves);
    return cudaGetLastError();
}
} // namespace cloudsllm::dcp

namespace cloudsllm::matched {
__global__ void store_one_tick(unsigned long long *p) {
    unsigned long long x;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(x));
    *p=x;
}
cudaError_t clock_write(unsigned long long *p,cudaStream_t s) {
    store_one_tick<<<1,1,0,s>>>(p);
    return cudaGetLastError();
}
}
