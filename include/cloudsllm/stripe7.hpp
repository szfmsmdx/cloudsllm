#pragma once

namespace cloudsllm::dcp::stripe7 {
// This is an ownership change for queries only. Key pages stay interleaved
// by position, and the radix order within each query never changes.
inline constexpr int peers=8, top=2048;
constexpr bool shape(int batch,int steps,int span) {
    return steps==5 && batch>=peers && batch<=48 && span>top;
}
constexpr bool eligible(bool verify5,int batch,int steps,int span,bool tiled,bool pushed) {
    return verify5 && shape(batch,steps,span) && tiled && pushed;
}

#if defined(__CUDACC__)
#define CLOUDSLLM_DCP7_HD __host__ __device__
#else
#define CLOUDSLLM_DCP7_HD
#endif
CLOUDSLLM_DCP7_HD constexpr int owner(int query) { return query%peers; }
CLOUDSLLM_DCP7_HD constexpr int slot(int query) { return query/peers; }
CLOUDSLLM_DCP7_HD constexpr int query(int rank,int local) { return local*peers+rank; }

// The push and the selector both consume a page-rounded causal prefix,
// padded to at least 2048 keys. End is exclusive, including a query's key.
CLOUDSLLM_DCP7_HD constexpr int width(int end) {
    return end<=top ? top/peers : ((end+63)/64)*(64/peers);
}
#undef CLOUDSLLM_DCP7_HD
} // namespace cloudsllm::dcp::stripe7
