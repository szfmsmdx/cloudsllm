// Test-only comparison of the production post and reference object files.
#include "cloudsllm/residual3.cuh"

using namespace cloudsllm;
using ops::bf;
extern "C" int post7_run(int candidate,int rows,int k,const bf** inputs,
                         const float* query,const bf* gamma,bf* norm,bf* tap,cudaStream_t stream) {
    if(k<1 || k>9)return cudaErrorInvalidValue;
    ops::Mix a{};
    a.count=k;
    for(int i=0;i<k;++i)a.residual[i]=inputs[i];
    a.query=query;
    a.gamma=gamma;
    a.normalized=norm;
    a.mixed=tap;
    return candidate ? residual3::post7(a,rows,stream) : ops::mix_norm(a,rows,stream);
}
