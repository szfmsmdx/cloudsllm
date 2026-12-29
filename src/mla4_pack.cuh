#pragma once
#include <cuda_runtime.h>
// BF16 [96,n,512] and [n,96,192] -> E4M3 [n,128,576], pad heads zero.
extern "C" cudaError_t cloudsllm_mla4_pack(const void* nope,const void* full,
                                           void* out,int n,cudaStream_t stream);
