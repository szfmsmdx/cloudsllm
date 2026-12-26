#include "cloudsllm/checkpoint.hpp"
#include "cloudsllm/network.hpp"
#include "cloudsllm/draft.hpp"
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <vector>
#include <cstring>
#include <c10/cuda/CUDAStream.h>

namespace cloudsllm {
struct Checkpoints::Impl {
    Network* net{};
    Draft* draft{};
    std::vector<void*> slots;
    ~Impl() { for (auto p:slots) if (p) cudaFreeHost(p); }
};
Checkpoints::Checkpoints(Network& net,Draft* draft,int count)
    :impl_(std::make_unique<Impl>()) {
    TORCH_CHECK(count>=0 && count<=2048);
    impl_->net=&net;
    impl_->draft=draft;
    impl_->slots.resize(count);
}
Checkpoints::~Checkpoints()=default;

void Checkpoints::copy(int gpu,int cpu,bool load) {
    auto& m=*impl_;
    auto& address=m.slots.at(cpu);
    if (!address) {
        TORCH_CHECK(!load,"Missing host checkpoint");
        C10_CUDA_CHECK(cudaHostAlloc(&address,slot_bytes,cudaHostAllocDefault));
    }
    auto* data=static_cast<unsigned char*>(address);
    m.net->checkpoint(gpu,data,load);
    if (m.draft) m.draft->checkpoint(gpu,data+target_bytes,load);
}
bool Checkpoints::equal(int left,int right) const {
    auto& m=*impl_;
    void *a=m.slots.at(left),*b=m.slots.at(right);
    TORCH_CHECK(a && b,"Missing host checkpoint");
    c10::cuda::getCurrentCUDAStream().synchronize();
    return std::memcmp(a,b,m.draft?slot_bytes:target_bytes)==0;
}
} // namespace cloudsllm
