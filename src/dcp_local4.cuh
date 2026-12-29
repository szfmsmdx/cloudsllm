#pragma once

#include "cloudsllm/dcp.cuh"
#include <cstddef>

namespace cloudsllm::dcp {
// Build a transient owner-major FP8 panel. Source pages are local to the
// caller. multicast=0 writes the caller's segment locally for offline checks.
extern "C" cudaError_t dcp4_publish(Layout m,const uint8_t* pages,uint8_t* panel,
                                     size_t capacity,int multicast,cudaStream_t stream);

// Same owner-major panel, multicast only. Bounded launch for concurrent PICK3.
extern "C" cudaError_t dcp6_publish(Layout m,const uint8_t* pages,uint8_t* panel,
                                     size_t capacity,cudaStream_t stream);

// Single-request 8K/16K prefill, plus opted-in 2K/4K. Reference is the IPC
// gather output. A mismatch sets *error; it never changes the selected data.
extern "C" cudaError_t dcp4_gather(Layout m,const uint8_t* panel,const int64_t* ids,
                                   int count,int first,int n,bf* out,
                                   const bf* reference,int* error,cudaStream_t stream);
} // namespace cloudsllm::dcp
