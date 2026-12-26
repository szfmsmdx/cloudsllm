#include "cloudsllm/paged.hpp"
#include "cloudsllm/dcp.cuh"
#include "cloudsllm/select.cuh"
#include <cstdlib>
#include "cloudsllm/network.hpp"
#include "cloudsllm/weights.hpp"

#include <ATen/ATen.h>
#include "cloudsllm/timing.hpp"
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <array>
#include <cstring>

namespace cloudsllm {
using at::Tensor;
using namespace dcp;
namespace {
cudaStream_t current() { return c10::cuda::getCurrentCUDAStream().stream(); }
bf* raw(const Tensor& t) {
    TORCH_CHECK(t.is_contiguous());
    return reinterpret_cast<bf*>(t.data_ptr<at::BFloat16>());
}
}

struct PagedPool::Impl {
    std::shared_ptr<Parallel> group;
    int rows, layers;
    uint8_t* local = nullptr;
    std::array<uint8_t*,ranks> peers{};
    Tensor indices;
    bool tiled = std::getenv("CLOUDSLLM_TILED_INDEX") &&
                 std::strcmp(std::getenv("CLOUDSLLM_TILED_INDEX"),"1")==0;
    bool radix = std::getenv("CLOUDSLLM_RADIX_TOPK") &&
                 std::strcmp(std::getenv("CLOUDSLLM_RADIX_TOPK"),"1")==0;
    ~Impl() {
        for (auto* ptr : peers) if (ptr && ptr != local) cudaIpcCloseMemHandle(ptr);
        if (local) cudaFree(local);
    }
};
PagedPool::~PagedPool() = default;
PagedPool::PagedPool(int pages,int layers,std::shared_ptr<Parallel> g)
    : impl_(std::make_unique<Impl>()) {
    auto& p = *impl_;
    TORCH_CHECK(pages > 0 && pages <= (1<<20) && layers > 0 && layers <= 24 && g);
    p.group = std::move(g);
    p.rows = pages*8;
    p.layers = layers;
    const int rank = p.group->rank();
    auto opts = at::TensorOptions().device(at::kCUDA,rank);
    p.indices = at::empty({layers,p.rows,index_dim},opts.dtype(at::kBFloat16));
    C10_CUDA_CHECK(cudaMalloc(&p.local,size_t(layers)*p.rows*kv_dim));
    cudaIpcMemHandle_t handle;
    C10_CUDA_CHECK(cudaIpcGetMemHandle(&handle,p.local));
    auto local = at::empty({int(sizeof(handle))},opts.dtype(at::kByte));
    C10_CUDA_CHECK(cudaMemcpyAsync(local.data_ptr(),&handle,sizeof(handle),
                                   cudaMemcpyHostToDevice,current()));
    auto all = p.group->gather(local).cpu();
    for (int i=0; i<ranks; ++i) {
        if (i == rank) p.peers[i] = p.local;
        else {
            std::memcpy(&handle,all[i].const_data_ptr(),sizeof(handle));
            void* remote{};
            C10_CUDA_CHECK(cudaIpcOpenMemHandle(&remote,handle,cudaIpcMemLazyEnablePeerAccess));
            p.peers[i] = static_cast<uint8_t*>(remote);
        }
    }
}

Retriever::Retriever(const Weights& w, int layer, int number) : number_(number) {
    auto p = "model.layers."+std::to_string(layer)+".self_attn.";
    auto index = p+"indexer.";
    wk_ = w.get(index+"wk.weight");
    wq_ = w.get(index+"wq_b.weight");
    mix_ = w.get(index+"weights_proj.weight");
    norm_ = w.get(index+"k_norm.weight").to(at::kFloat);
    bias_ = w.get(index+"k_norm.bias").to(at::kFloat);
    query_ = w.get(p+"q_b_proj.weight");
    auto kv = w.get(p+"kv_b_proj.weight").view({96,256,512});
    keys_ = kv.narrow(1,0,128).contiguous();
    values_ = kv.narrow(1,128,128).transpose(1,2).contiguous();
}

Tensor Retriever::run(const PagedPool& pool, const Tensor& pages, const Tensor& lengths,
                      int span, const Tensor& x, const Tensor& qa, const Tensor& kv) const {
    auto& p = pool.data();
    int rank = p.group->rank();
    int rows = x.size(0), b = lengths.numel(), n = (rows+ranks-1)/ranks;
    TORCH_CHECK(b >= 1 && rows%b == 0 && rows <= 16384 && number_ < p.layers &&
                span > 0 && pages.size(0)==b && pages.size(1)*64 >= span &&
                pages.is_contiguous() && lengths.is_contiguous() &&
                pages.device()==x.device() && lengths.device()==x.device());
    Layout m{pages.data_ptr<int>(),lengths.data_ptr<int>(),int(pages.size(1)),
             b,rows/b,p.rows,((span+63)/64)*8,rank};
    auto* index = raw(p.indices[number_]);
    auto k = at::layer_norm(at::mm(x,wk_.t()).to(at::kFloat),{index_dim},norm_,bias_,1e-6)
                 .to(at::kBFloat16);
    const size_t offset = size_t(number_)*p.rows*kv_dim;
    C10_CUDA_CHECK(dcp::store(m,raw(kv),raw(k),p.local+offset,index,current()));

    int count = std::min(top_k,m.local_span*ranks);
    int first = rank*n;
    Tensor ids;
    if (span<=top_k) {
        // Every causal key fits. Skip query scores but synchronize after
        // stores, before reading the other ranks' KV over IPC.
        ids=at::empty({n,count},pages.options().dtype(at::kLong));
        C10_CUDA_CHECK(dcp::enumerate(m,first,n,count,ids.data_ptr<int64_t>(),current()));
        auto barrier=at::ones({1},pages.options());
        timing::mark(timing::Stage::index);
        p.group->reduce(barrier);
        timing::mark(timing::Stage::exchange);
    } else {
        auto scores=at::empty({ranks,n,m.local_span},x.options().dtype(at::kFloat));
        auto q=at::mm(qa,wq_.t());
        auto weights=at::mm(x,mix_.t());
        auto scorer=p.tiled?dcp::score_tiled:dcp::score;
        C10_CUDA_CHECK(scorer(m,raw(q),raw(weights),index,scores.data_ptr<float>(),current()));
        timing::mark(timing::Stage::index);
        auto global=p.group->exchange(scores);
        scores=Tensor();
        timing::mark(timing::Stage::exchange);
        if (p.radix) {
            auto bytes=cloudsllm_select_workspace(n,m.local_span);
            TORCH_CHECK(bytes>0);
            auto work=at::empty({int64_t(bytes)},pages.options().dtype(at::kByte));
            ids=at::empty({n,count},pages.options().dtype(at::kLong));
            C10_CUDA_CHECK(cloudsllm_select(global.const_data_ptr<float>(),n,m.local_span,
                           ids.data_ptr<int64_t>(),work.data_ptr(),bytes,current()));
        } else {
            auto transposed=global.transpose(0,1).contiguous().view({n,-1});
            global=Tensor();
            auto [best,positions]=transposed.topk(count,-1,true,false);
            ids=positions.masked_fill_(best.isneginf(),-1);
        }
    }
    auto invalid=ids<0;
    timing::mark(timing::Stage::topk);
    // Multiply q_nope by Wk before reading compact keys. The 64 unrotated
    // channels stay in the dot product; softmax still uses sqrt(192).
    Tensor query_input;
    if (first+n <= rows) query_input = qa.narrow(0,first,n);
    else {
        query_input = at::zeros({n,qa.size(1)},qa.options());
        if (first < rows) query_input.narrow(0,0,rows-first).copy_(qa.narrow(0,first,rows-first));
    }
    auto full_q = at::mm(query_input,query_.t()).view({n,96,192});
    auto q_nope = at::bmm(full_q.narrow(2,0,128).transpose(0,1),keys_).transpose(0,1);
    auto absorbed = at::cat({q_nope,full_q.narrow(2,128,64)},2);
    Peers readers{};
    for (int i=0; i<ranks; ++i) readers.kv[i] = p.peers[i]+offset;
    auto context = at::empty({n,96,512},x.options());
    for (int start=0; start<n; start+=256) {
        int tile = std::min(n-start,256);
        auto selected = at::empty({tile,count,kv_dim},x.options());
        C10_CUDA_CHECK(dcp::gather(m,readers,ids.data_ptr<int64_t>()+start*count,count,
                                     first+start,tile,raw(selected),current()));
        auto attn = at::bmm(absorbed.narrow(0,start,tile),selected.transpose(1,2)).to(at::kFloat);
        auto mask = invalid.narrow(0,start,tile).unsqueeze(1);
        attn.mul_(1.0/std::sqrt(192.)).masked_fill_(mask,-INFINITY);
        auto probs = at::softmax(attn,-1).masked_fill_(mask,0).to(at::kBFloat16);
        context.narrow(0,start,tile).copy_(at::bmm(probs,selected.narrow(2,0,512)));
    }
    // Each rank consumes only 12 of the 96 heads. Route disjoint slices
    // instead of gathering and discarding seven eighths of the output.
    auto result=at::bmm(context.transpose(0,1),values_).view({ranks,12,n,128})
                    .transpose(1,2).contiguous();
    timing::mark(timing::Stage::attention);
    auto output=p.group->exchange(result).view({n*ranks,12*128}).narrow(0,0,rows);
    timing::mark(timing::Stage::gather);
    return output;
}
} // namespace cloudsllm
