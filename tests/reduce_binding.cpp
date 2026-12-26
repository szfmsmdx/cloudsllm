// Standalone test communicator. Link this file only into _reduce_test.so.
#include "cloudsllm/network.hpp"
#include "cloudsllm/reduce.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <nccl.h>
#include <torch/csrc/utils/pybind.h>
#include <cstring>

namespace cloudsllm {
namespace {
void check(ncclResult_t result) {
    TORCH_CHECK(result == ncclSuccess, ncclGetErrorString(result));
}
}  // namespace

struct Parallel::Impl {
    int rank;
    ncclComm_t comm{};
};

std::string unique_id() {
    ncclUniqueId id{};
    check(ncclGetUniqueId(&id));
    return {id.internal, sizeof(id.internal)};
}

Parallel::Parallel(const std::string& id, int rank) : impl_(std::make_unique<Impl>()) {
    ncclUniqueId key{};
    TORCH_CHECK(rank >= 0 && rank < 8 && id.size() == sizeof(key.internal));
    std::memcpy(key.internal, id.data(), id.size());
    impl_->rank = rank;
    check(ncclCommInitRank(&impl_->comm, 8, key, rank));
}

Parallel::~Parallel() {
    if (impl_->comm) ncclCommDestroy(impl_->comm);
}

int Parallel::rank() const { return impl_->rank; }

at::Tensor Parallel::gather(const at::Tensor& x) const {
    TORCH_CHECK(x.is_contiguous() && x.is_cuda() && x.get_device() == rank());
    auto shape = x.sizes().vec();
    shape.insert(shape.begin(), 8);
    auto out = at::empty(shape, x.options());
    check(ncclAllGather(x.const_data_ptr(), out.mutable_data_ptr(), x.nbytes(), ncclUint8,
                        impl_->comm, c10::cuda::getCurrentCUDAStream().stream()));
    return out;
}

void Parallel::reduce(at::Tensor& x) const {
    TORCH_CHECK(x.is_contiguous() && x.is_cuda() && x.get_device() == rank());
    TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kBFloat16);
    auto type = x.scalar_type() == at::kFloat ? ncclFloat32 : ncclBfloat16;
    check(ncclAllReduce(x.const_data_ptr(), x.mutable_data_ptr(), x.numel(), type, ncclSum,
                        impl_->comm, c10::cuda::getCurrentCUDAStream().stream()));
}
}  // namespace cloudsllm

PYBIND11_MODULE(_reduce_test, m) {
    namespace py = pybind11;
    using namespace cloudsllm;
    using Unlock = py::call_guard<py::gil_scoped_release>;
    m.def("unique_id", [] { return py::bytes(unique_id()); });
    py::class_<Parallel>(m, "Parallel", py::module_local())
        .def(py::init<const std::string&, int>(), Unlock())
        .def("gather", &Parallel::gather, Unlock())
        .def("reduce", &Parallel::reduce, Unlock());
    py::class_<PeerReduce>(m, "PeerReduce", py::module_local())
        .def_static("create", &PeerReduce::create, Unlock())
        .def("run", &PeerReduce::run, Unlock())
        .def("close", &PeerReduce::close, Unlock());
}
