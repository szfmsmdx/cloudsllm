#pragma once
#include "cloudsllm/dcp.cuh"
#include <cstddef>

namespace cloudsllm::dcp {

// Direct enumeration when every causal key fits; output is encoded for gather().
cudaError_t enumerate(Layout map, int first, int queries, int count, int64_t* selected,
                      cudaStream_t stream);

// Input [8,queries,local_span] is the raw output of the score all-to-all.
// Output [queries,2048] contains encoded key indices, -1 after the valid
// entries. Ordering is stable across right-padding the rank-local key spans.
extern "C" std::size_t cloudsllm_select_workspace(int queries, int local_span);
extern "C" cudaError_t cloudsllm_select(const float* scores, int queries, int local_span,
                                       int64_t* selected, void* workspace, std::size_t bytes,
                                       cudaStream_t stream);
// Destination panels are disjoint by sender. Reuse is fenced between
// layers by the output exchange. Synchronize senders before selection.
struct ScorePeers { float* data[ranks]; };
extern "C" cudaError_t cloudsllm_push_scores(Layout map,const float* local,
                                             ScorePeers peers,cudaStream_t stream);
extern "C" cudaError_t cloudsllm_select_rows(Layout map,const float* scores,int queries,
                                             int64_t* selected,void* workspace,std::size_t bytes,
                                             cudaStream_t stream);
// Paired entry points for cyclic query ownership. Keep the sender-major
// inbox strides and the existing post-push and post-attention fences.
cudaError_t push_stripe7(Layout map,const float* local,ScorePeers peers,cudaStream_t stream);
cudaError_t select_stripe7(Layout map,const float* scores,int queries,int64_t* selected,
                           void* workspace,std::size_t bytes,cudaStream_t stream);
} // namespace cloudsllm::dcp
