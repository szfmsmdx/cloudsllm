#pragma once

namespace cloudsllm::decode7 {
// TP8 owns contiguous, equally sized slices of the flattened projection.
// One BF16x8 vector is 16 B. Ownership need not end at a row boundary.
inline constexpr int ranks=8, width=7168, vectors_per_row=width/(8*ranks);
inline constexpr int blocks=10, unroll=7, slots=16, stride=32;
inline constexpr int gate_blocks=16, gate_unroll=5, gate_slot=blocks;
// BF16 element offsets, independent of the current graph's row count.
inline constexpr int stage_span=240*width, audit_offset=2*stage_span;
inline constexpr int signal_bytes=128<<10; // offset in the arena's 2 MiB signal region
static_assert(gate_slot<slots && width%(8*ranks)==0);
static_assert(signal_bytes + slots*(stride+1)*4 <= (2<<20));
static_assert(blocks*8*unroll==5*vectors_per_row);
static_assert(gate_blocks*7*gate_unroll==5*vectors_per_row);

struct Plan {
    int rows=0;
    // exact describes tile coverage, not bitwise equivalence to NCCL.
    // all means the caller preserves all eight live snapshots.
    bool exact=false, all=false, gate=false;

    constexpr bool active() const {
        return exact && all && rows>=150 && rows<=240 && rows%5==0;
    }
    constexpr bool direct(int layer) const {
        return active() && unsigned(layer)<93;
    }
    constexpr bool add(int layer) const { return gate && direct(layer) && layer%12!=0; }
    constexpr int offset(int layer) const { return gate && (layer&1) ? stage_span : 0; }
    constexpr int threads() const { return (gate?7:8)*(rows/5); }
    constexpr int vectors() const { return rows*vectors_per_row; }
};

// Decide before projecting into shared storage, identically on every rank.
// Keep B=30..36 on NCCL: direct NVLS can change BF16 rounding and model
// outputs there. Geometric support alone is not a reason to select a tile.
constexpr Plan select(int batch,int steps,bool verify,bool paged,bool ready,bool gate=false) {
    if(!ready || !verify || !paged || steps!=5 || batch<37 || batch>48) return {};
    return {batch*5,true,true,gate};
}
} // namespace cloudsllm::decode7
