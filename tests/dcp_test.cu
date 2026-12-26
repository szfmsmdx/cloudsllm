#include "cloudsllm/dcp.cuh"

using namespace cloudsllm::dcp;

// Exercise all eight owner offsets in one process. Peer IPC and NCCL are
// separately exercised by the distributed probe.
extern "C" int index_test(Layout m, const bf* q, const bf* w, const bf* keys,
                          const bf* values, bf* local_keys, uint8_t* local_kv,
                          float* scores, cudaStream_t stream) {
    auto rc = store(m,values,keys,local_kv,local_keys,stream);
    if (rc != cudaSuccess) return rc;
    return score(m,q,w,local_keys,scores,stream);
}
extern "C" int gather_test(Layout m, const uint8_t* kv, const int64_t* ids,
                           int count, bf* selected, cudaStream_t stream) {
    Peers p{};
    for (int i=0; i<ranks; ++i) p.kv[i] = kv + size_t(i)*m.rows*kv_dim;
    return gather(m,p,ids,count,0,m.steps*m.batch,selected,stream);
}

extern "C" int compare_score(Layout m, const bf* q, const bf* w, const bf* index,
                             float* scores, int tiled, cudaStream_t stream) {
    return (tiled ? score_tiled : score)(m,q,w,index,scores,stream);
}
