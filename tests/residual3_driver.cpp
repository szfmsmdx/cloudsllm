// Small test adapter linked to the exact CUDA objects used by the engine.
// No test ABI, Python callback or debug allocation in the runtime itself.
#include "cloudsllm/residual3.cuh"
using namespace cloudsllm;
using ops::bf;

extern "C" int mix_trial(int fast,int m,int count,const bf** x,const float* q,
                          const bf* gamma,bf* y,bf* tap,const bf* add,bf* updated,cudaStream_t s) {
    ops::Mix a{};
    for(int i=0;i<count;i++)a.residual[i]=x[i];
    a.count=count;a.query=q;a.gamma=gamma;a.normalized=y;a.mixed=tap;
    if(!fast)return ops::mix_norm(a,m,s);
    return residual3::mix(a,m,add,updated,s);
}
extern "C" int gate_trial(bf* base,bf* mc,int cap,cudaStream_t s) {
    return residual3::fence({base,mc,cap},s);
}
extern "C" int norm_trial(bf* base,bf* mc,int cap,const bf* gamma,bf* local,int rows,int rank,cudaStream_t s) {
    return residual3::norm({base,mc,cap},gamma,local,rows,rank,s);
}
extern "C" int finish_trial(bf* base,bf* mc,int cap,const bf* p,const bf* z,int rows,int rank,cudaStream_t s) {
    return residual3::finish({base,mc,cap},p,z,rows,rank,s);
}
