#pragma once
#include "cloudsllm/dcp.cuh"
#include <cstddef>
#include <cstdlib>

// Single-request prefill; fixed 1/8-query ownership, exactly the same DCP IDs
// as dcp::gather. Persistent cache remains BF16 so mixed paths and eviction
// work without format flags. The dense E4M3 panel is temporary, per layer.
namespace cloudsllm::dcp {
inline constexpr int index3_bytes=132; // per key, grouped by tiles of 128
inline constexpr size_t index3_scratch=65536; // bytes per query for segmented selection
inline constexpr int index4_cap=7168; // maximum candidates in one shared row list
inline constexpr int index3_max_steps=16384;
inline constexpr int index3_max_span=524288;
// Host dispatch: use the same opt-in for the Retriever and the individual
// CUDA entry points. Keep the original chunk sizes independent of WIDE4.
inline bool index3_steps(int steps) {
    if(steps==2048 || steps==4096)return true;
    if(steps!=8192 && steps!=index3_max_steps)return false;
    auto flag=std::getenv("CLOUDSLLM_WIDE4");
    return flag && flag[0]=='1' && !flag[1];
}
inline bool index3_panel(Layout m) {
    return m.batch==1 && index3_steps(m.steps) && m.rank>=0 && m.rank<ranks &&
           m.lengths && m.local_span>=m.steps/ranks &&
           m.local_span<=index3_max_span/ranks && !(m.local_span%128);
}
// The maximum dense matrix has 2^30 FP32 elements. Its byte count is
// exactly 4 GiB, so byte calculations must not use unsigned int either.
static_assert((index3_max_steps/ranks)*index3_max_span==(1<<30));
static_assert(sizeof(size_t)>=8);
// SCORE5's two TMA sources are [8,L,128] E4M3 followed by [8,L]
// FP32. Each producer writes its own two slices at the final addresses.
// Unlike INDEX3, even a non-multicast test call needs a full panel.
inline bool index5_panel(Layout m) {
    return index3_panel(m) && m.pages && !(m.local_span%256);
}
extern "C" cudaError_t index5_pack(Layout map,const bf* q,const bf* gates,const bf* index,
                                  uint8_t* q8,float* w,uint8_t* k8,int multicast,
                                  cudaStream_t stream);
extern "C" cudaError_t index5_score(Layout map,const uint8_t* q8,const float* w,
                                   const uint8_t* panel,float* scores,cudaStream_t stream);
extern "C" cudaError_t index3_pack(Layout map,const bf* q,const bf* gates,const bf* index,
                                  uint8_t* q8,float* w,uint8_t* k8,int multicast,
                                  cudaStream_t stream);
extern "C" cudaError_t index3_score(Layout map,const uint8_t* q8,const float* w,
                                    const uint8_t* k8,float* scores,cudaStream_t stream);
extern "C" cudaError_t index3_select(Layout map,const float* scores,int64_t* ids,
                                     void* scratch,size_t bytes,cudaStream_t stream);
extern "C" bool index4_available();
extern "C" cudaError_t index4_select(Layout map,const float* scores,int64_t* ids,
                                    void* scratch,size_t bytes,cudaStream_t stream);
} // namespace cloudsllm::dcp
