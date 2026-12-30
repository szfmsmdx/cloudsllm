// Thin test FFI over the same DCP and selector objects as the engine.
#include "cloudsllm/dcp.cuh"
#include "cloudsllm/select.cuh"

using namespace cloudsllm::dcp;
extern "C" int test7_score(Layout m,int trim,const bf* q,const bf* w,const bf* k,
                            float* scores,cudaStream_t stream) {
    auto fn=trim?score_trim7:score_tiled;
    return fn(m,q,w,k,scores,stream);
}
extern "C" int test7_push(Layout m,int stripe,const float* scores,ScorePeers dst,cudaStream_t stream) {
    auto fn=stripe?push_stripe7:cloudsllm_push_scores;
    return fn(m,scores,dst,stream);
}
extern "C" int test7_select(Layout m,int stripe,const float* scores,int n,int64_t* ids,
                             void* work,size_t bytes,cudaStream_t stream) {
    auto fn=stripe?select_stripe7:cloudsllm_select_rows;
    return fn(m,scores,n,ids,work,bytes,stream);
}
extern "C" int test7_gather(Layout m,int stripe,Peers peers,const int64_t* ids,int n,
                             bf* out,cudaStream_t stream) {
    if (stripe) return gather_stripe7(m,peers,ids,n,out,stream);
    return gather(m,peers,ids,top_k,m.rank*n,n,out,stream);
}
