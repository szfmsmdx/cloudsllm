#pragma once
#include <cstddef>
#include <cstdlib>

// All buffers are contiguous CUDA allocations on the current device. FFI sees
// one query per request (n independent requests), 128 padded heads and exact
// token indices into the shared 64-row HND cache, not physical page numbers.
struct Mla4 {
    void *stream, *q, *kv, *ids, *lengths, *out, *workspace, *counter;
    int device, sm_count, n, rows;
    static constexpr int scratch_bytes = 256 << 20;
    // This capability is deliberately narrower than the 8K/16K path:
    // all required features must be opted into, including fused packing.
    // Re-read flags between eager runs; never reinterpret a 4K chunk as
    // four independent requests or alter graph-captured verify shapes.
    static bool small(int local_queries) {
        if(local_queries!=256 && local_queries!=512)return false;
        auto enabled=[](const char* name) {
            const char* s=std::getenv(name);
            return s && s[0]=='1' && !s[1];
        };
        return enabled("CLOUDSLLM_MLA4_SMALL") && enabled("CLOUDSLLM_WIDE4") &&
               enabled("CLOUDSLLM_INDEX3") && enabled("CLOUDSLLM_LOCAL_KV4") &&
               enabled("CLOUDSLLM_MLA4") && enabled("CLOUDSLLM_MLA4_PACK");
    }
};
extern "C" const char* cloudsllm_mla4(Mla4*);
