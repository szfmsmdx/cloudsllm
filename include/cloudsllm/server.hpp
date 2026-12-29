#pragma once

#include "cloudsllm/wire.hpp"
#include <atomic>
#include <chrono>
#include <memory>

namespace cloudsllm {
class Network;
class Draft;
class Parallel;

struct Statistics {
    std::atomic<uint64_t> arrivals{}, queued{}, running{}, completed{}, errors{}, cancellations{},
        prompts{}, cached{}, generated{}, prefill{}, verify{}, wait_us{}, admitted{}, ttft_us{},
        first_tokens{}, rejected{}, evictions{}, prefill_passes{}, prefill_requests{}, decode_passes{},
        decode_time_us{}, prefill_time_us{}, protocol_errors{}, metrics_errors{};
    std::atomic<uint64_t> host_writes{},host_reads{},host_io_us{},checkpoint_io_us{},
        checkpoint_saves{},checkpoint_loads{},snapshot_count{},snapshot_evictions{};
    std::array<std::atomic<uint64_t>,5> kept{};
    std::string prometheus() const;
};

using Clock = std::chrono::steady_clock;

class Client {
public:
    Client(int fd, wire::Request request, Clock::time_point arrived);
    Client(const Client&) = delete;
    Client& operator=(const Client&) = delete;
    ~Client();
    bool disconnected() const;
    void send(std::span<const wire::Word> tokens);
    void finish(wire::Word cached, bool stop);
    void fail() noexcept;
    wire::Request input;
    wire::Output output;
    Clock::time_point arrival;
    Clock::time_point enqueued{};
    uint64_t sequence=0;
private:
    int fd_;
};

class Listener {
public:
    Listener(const std::string& path, std::shared_ptr<Statistics> stats);
    Listener(const Listener&) = delete;
    Listener& operator=(const Listener&) = delete;
    ~Listener();
    std::shared_ptr<Client> take(bool block);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct Settings {
    int pages;
    int host_gib;
    int host_checkpoints;
    int states;
    int max_active;
    int prefill_chunk;
    int decode_interval;
    int prefill_batch;
    bool distributed;
    int graphs;
    std::string socket;
};

void serve(Network& network, Draft* draft, Parallel& group, const Settings& settings);
} // namespace cloudsllm
