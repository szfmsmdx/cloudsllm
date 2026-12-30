#pragma once
#include "cloudsllm/decode7_plan.hpp"
#include "cloudsllm/residual3.cuh"

namespace cloudsllm::decode7 {
// Query once at TP8 initialization, outside capture. All ranks must agree
// before issuing the first direct projection.
bool available(int rank);

// In-place BF16 sum at arena.local + plan.offset(layer). Calls and graph replays
// must be serialized on the same stream in identical order on all ranks.
// Each rank zeroes the arena's signal area once before the startup barrier;
// never reset these counters on request changes, shape changes or capture.
// Gate mode uses two alternating slots. For plan.add(layer), previous must
// be the replicated BF16 prefix in the preceding slot, including its FFN.
// Clone completed snapshots before their slot is reused. Gate audits also
// write the raw sum at audit_offset, before the optional prefix addition.
cudaError_t pull(residual3::Arena arena,Plan plan,int rank,cudaStream_t stream,
                 int layer=0,const ops::bf* previous=nullptr,bool audit=false);
} // namespace cloudsllm::decode7
