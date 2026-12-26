#include "cloudsllm/server.hpp"
#include "cloudsllm/draft.hpp"
#include "cloudsllm/distributed_draft.hpp"
#include "cloudsllm/verify.hpp"
#include "cloudsllm/network.hpp"
#include "cloudsllm/weights.hpp"
#include "cloudsllm/timing.hpp"
#include "cloudsllm/checkpoint.hpp"
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace cloudsllm;
using Unlock = py::call_guard<py::gil_scoped_release>;

namespace {
struct Profile {
    timing::Meter timer{true};
    std::atomic<uint64_t> elapsed{};
    bool started=false;
    void start(int batch,int steps,int span,int64_t seen,bool verify) {
        TORCH_CHECK(!started && !timing::active);
        elapsed=0;
        started=true;
        timer.start(batch,steps,span,seen,verify?"verify":"prefill",elapsed);
    }
    void stop() {
        TORCH_CHECK(started);
        timer.stop();
        started=false;
    }
    double milliseconds() {
        TORCH_CHECK(!started);
        timer.poll();
        return elapsed.load()/1000.;
    }
};
} // namespace

PYBIND11_MODULE(_cloudsllm, m) {
    py::class_<Profile>(m,"Profile")
        .def(py::init<>())
        .def("start",&Profile::start)
        .def("stop",&Profile::stop)
        .def("milliseconds",&Profile::milliseconds);
    m.def("unique_id", []() {return py::bytes(unique_id());});
    py::class_<Parallel, std::shared_ptr<Parallel>>(m,"Parallel")
        .def(py::init<const std::string&,int>(),Unlock())
        .def("broadcast",&Parallel::broadcast,Unlock())
        .def("gather",&Parallel::gather,Unlock());
    py::class_<Weights>(m,"Weights")
        .def(py::init<const std::string&,const std::string&,int>(),Unlock())
        .def("get",&Weights::get,py::arg("name"),py::arg("dim")=-1,
             py::arg("parts")=8,py::arg("part")=-1,Unlock());
    py::class_<Draft>(m,"Draft")
        .def(py::init<const Weights&,const at::Tensor&,const at::Tensor&,int>(),Unlock())
        .def("select",&Draft::select,Unlock())
        .def("clear",&Draft::clear,Unlock())
        .def("copy_state",&Draft::copy_state,Unlock())
        .def("reset",&Draft::reset,Unlock())
        .def("same_state",&Draft::same_state,Unlock())
        .def("append",&Draft::append,Unlock())
        .def("propose",&Draft::propose,Unlock());
    py::class_<DistributedDraft>(m,"DistributedDraft")
        .def(py::init<Draft&,const Parallel&>(),py::keep_alive<1,2>(),py::keep_alive<1,3>())
        .def(py::init<Draft&,const Parallel&,std::string>(),py::keep_alive<1,2>(),py::keep_alive<1,3>())
        .def("graph_replays",&DistributedDraft::graph_replays,Unlock())
        .def("propose",&DistributedDraft::propose,Unlock())
        .def("verify",&DistributedDraft::verify,Unlock())
        .def("append",&DistributedDraft::append,Unlock());
    py::class_<Verify>(m,"Verify")
        .def(py::init<Network&,Draft*,Parallel&,bool,int>(),py::keep_alive<1,2>(),
             py::keep_alive<1,3>(),py::keep_alive<1,4>())
        .def(py::init<Network&,Draft*,Parallel&,bool,int,std::string>(),py::keep_alive<1,2>(),
             py::keep_alive<1,3>(),py::keep_alive<1,4>())
        .def("draft_graph_replays",&Verify::draft_graph_replays,Unlock())
        .def("run",&Verify::run,Unlock());
    m.def("sample_target",&sample_target,Unlock());
    m.def("verify_block",&verify_block,Unlock());
    py::class_<Network>(m,"Network")
        .def(py::init<const Weights&,std::shared_ptr<Parallel>,int>(),Unlock())
        .def("chunked",&Network::chunked)
        .def("enable_paged",&Network::enable_paged,Unlock())
        .def("transfer",&Network::transfer,Unlock())
        .def("select",&Network::select,Unlock())
        .def("clear",&Network::clear,Unlock())
        .def("copy_state",&Network::copy_state,Unlock())
        .def("reset",&Network::reset,Unlock())
        .def("forward",&Network::forward,py::arg("ids"),py::arg("span"),
             py::arg("verify")=false,py::arg("features")=false,py::arg("last_only")=true,Unlock())
        .def("commit",&Network::commit,Unlock())
        .def_property_readonly("lengths",&Network::lengths)
        .def_property_readonly("error",&Network::error)
        .def_property_readonly("embedding",&Network::embed)
        .def_property_readonly("head",&Network::head);
    py::class_<Checkpoints>(m,"Checkpoints")
        .def(py::init<Network&,Draft*,int>(),py::keep_alive<1,2>(),py::keep_alive<1,3>())
        .def("copy",&Checkpoints::copy,Unlock())
        .def("equal",&Checkpoints::equal,Unlock());
    m.def("serve",[](Network& network, Draft* draft, Parallel& group,
                     int pages, int host_gib, int host_checkpoints, int states, int active, int chunk, int interval, int prefill_batch,
                     bool distributed, int graphs, const std::string& socket) {
        serve(network,draft,group,{pages,host_gib,host_checkpoints,states,active,chunk,interval,prefill_batch,distributed,graphs,socket});
    },Unlock());
}
