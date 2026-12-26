#pragma once
#include <cstddef>
#include <memory>

namespace cloudsllm {
class Network;
class Draft;

// Optional cold checkpoint slots in addition to the device's hot slots.
// These are used only for complete immutable prefixes. The scheduler owns
// the page references and binds a cache entry to exactly one slot.
class Checkpoints {
public:
    static constexpr std::size_t target_bytes=69ull*12*(128*128*4+3*3*128*2);
    static constexpr std::size_t draft_bytes=5ull*1024*576+8;
    static constexpr std::size_t slot_bytes=target_bytes+draft_bytes;
    Checkpoints(Network& net,Draft* draft,int count);
    ~Checkpoints();
    void copy(int device_slot,int host_slot,bool load);
    // Synchronous round-trip diagnostic. Never called by the scheduler.
    bool equal(int left,int right) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace cloudsllm
