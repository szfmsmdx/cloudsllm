#include "cloudsllm/reduce.hpp"
#include "cloudsllm/reduce.cuh"
#include "cloudsllm/network.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <array>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace cloudsllm {
namespace {
using reduce::ranks;
struct Offer {
    cudaIpcMemHandle_t handle{};
    std::uint64_t capacity{};
    int rank{};
    int status{};
};

// Bootstrap through the existing NCCL communicator. IPC handles stay on
// this host and are never written to logs or the filesystem.
template<class T>
std::array<T, ranks> exchange(const Parallel& group, T value) {
    static_assert(std::is_trivially_copyable_v<T>);
    auto bytes = at::from_blob(&value, {int64_t(sizeof(T))}, at::TensorOptions().dtype(at::kByte));
    auto all = group.gather(bytes.to(at::Device(at::kCUDA, group.rank()))).cpu();
    std::array<T, ranks> result;
    std::memcpy(result.data(), all.const_data_ptr(), sizeof(T) * ranks);
    return result;
}

bool unanimous(const Parallel& group, bool ok) {
    auto votes = exchange(group, int(ok));
    for (int vote : votes) if (!vote) return false;
    return true;
}

cudaError_t prepare(Offer& offer, void** base) {
    int coop = 0, sms = 0, devices = 0;
    if (offer.capacity == 0 || offer.capacity > reduce::max_capacity) return cudaErrorNotSupported;
    auto rc = cudaGetDeviceCount(&devices);
    if (rc != cudaSuccess) return rc;
    if (devices != ranks) return cudaErrorNotSupported;
    rc = cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, offer.rank);
    if (rc != cudaSuccess) return rc;
    rc = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, offer.rank);
    if (rc != cudaSuccess) return rc;
    if (!coop || sms < reduce::max_blocks) return cudaErrorNotSupported;
    for (int r = 0; r < ranks; ++r) {
        if (r == offer.rank) continue;
        int peer = 0, atomics = 0;
        rc = cudaDeviceCanAccessPeer(&peer, offer.rank, r);
        if (rc != cudaSuccess) return rc;
        rc = cudaDeviceGetP2PAttribute(&atomics, cudaDevP2PAttrNativeAtomicSupported, offer.rank, r);
        if (rc != cudaSuccess) return rc;
        if (!peer || !atomics) return cudaErrorPeerAccessUnsupported;
    }
    // Export only a dedicated allocation; never share a PyTorch pool segment.
    constexpr std::size_t granularity = 2u << 20;
    const auto bytes = (offer.capacity + reduce::prefix + granularity - 1) & ~(granularity - 1);
    rc = cudaMalloc(base, bytes);
    if (rc != cudaSuccess) return rc;
    const auto stream = c10::cuda::getCurrentCUDAStream().stream();
    rc = cudaMemsetAsync(*base, 0, reduce::prefix, stream);
    if (rc != cudaSuccess) return rc;
    rc = cudaStreamSynchronize(stream);
    if (rc != cudaSuccess) return rc;
    return cudaIpcGetMemHandle(&offer.handle, *base);
}
}  // namespace

struct PeerReduce::Impl {
    reduce::Peers peers{};
    std::size_t capacity{};
};

PeerReduce::PeerReduce() : impl_(std::make_unique<Impl>()) {}

// Do not run collectives during exception unwinding. If close() cannot run
// because another worker failed, leave the IPC allocations to context teardown.
PeerReduce::~PeerReduce() = default;

std::unique_ptr<PeerReduce> PeerReduce::create(const Parallel& group, std::size_t capacity) {
    TORCH_CHECK(c10::cuda::current_device() == group.rank(), "Wrong device for peer reduction");
    auto result = std::unique_ptr<PeerReduce>(new PeerReduce);
    auto& p = result->impl_->peers;
    p.rank = group.rank();
    Offer offer{};
    offer.rank = p.rank;
    offer.capacity = capacity;
    offer.status = prepare(offer, &p.base[p.rank]);
    if (offer.status) (void)cudaGetLastError();
    const auto all = exchange(group, offer);
    for (int r = 0; r < ranks; ++r) {
        if (all[r].rank != r || all[r].status || all[r].capacity != capacity) {
            if (p.base[p.rank]) C10_CUDA_CHECK(cudaFree(p.base[p.rank]));
            return nullptr;  // No handles have been imported yet.
        }
    }
    bool mapped = true;
    for (int r = 0; r < ranks; ++r) {
        if (r == p.rank) continue;
        void* ptr = nullptr;
        auto rc = cudaIpcOpenMemHandle(&ptr, all[r].handle, cudaIpcMemLazyEnablePeerAccess);
        if (rc != cudaSuccess) {
            (void)cudaGetLastError();
            mapped = false;
            break;
        }
        p.base[r] = ptr;
    }
    result->impl_->capacity = capacity;
    if (!unanimous(group, mapped)) {
        result->close(group);
        return nullptr;
    }
    return result;
}

bool PeerReduce::run(at::Tensor& x) const {
    const auto& m = *impl_;
    const bool bf16 = x.scalar_type() == at::kBFloat16;
    if (!m.capacity || (!bf16 && x.scalar_type() != at::kFloat)) return false;
    const auto bytes = x.nbytes();
    if (!bytes || bytes > m.capacity || bytes % 16) return false;
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.get_device() == m.peers.rank &&
                c10::cuda::current_device() == m.peers.rank, "Invalid reduction tensor or stream");
    C10_CUDA_CHECK(reduce::launch(m.peers, x.mutable_data_ptr(), bytes, bf16,
                                  c10::cuda::getCurrentCUDAStream().stream()));
    return true;
}

void PeerReduce::close(const Parallel& group) {
    auto& m = *impl_;
    if (!m.capacity) return;
    auto& p = m.peers;
    TORCH_CHECK(c10::cuda::current_device() == p.rank && group.rank() == p.rank);
    // Fence all streams first. No rank may unmap an import while another
    // kernel is running, or free its export while any import remains open.
    C10_CUDA_CHECK(cudaDeviceSynchronize());
    TORCH_CHECK(unanimous(group, true));
    m.capacity = 0;
    bool closed = true;
    for (int r = 0; r < ranks; ++r) {
        if (r == p.rank || !p.base[r]) continue;
        if (cudaIpcCloseMemHandle(p.base[r]) != cudaSuccess) {
            (void)cudaGetLastError();
            closed = false;
        }
        p.base[r] = nullptr;
    }
    TORCH_CHECK(unanimous(group, closed), "Unable to close IPC imports on all ranks");
    C10_CUDA_CHECK(cudaFree(p.base[p.rank]));
    p.base[p.rank] = nullptr;
}
}  // namespace cloudsllm
