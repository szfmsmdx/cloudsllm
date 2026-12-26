#include "cloudsllm/paged.hpp"
#include "cloudsllm/dcp.cuh"
#include "cloudsllm/select.cuh"
#include "cloudsllm/stage.cuh"
#include "cloudsllm/compact_attention.cuh"
#include <vector>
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
    bool fuse = std::getenv("CLOUDSLLM_DSA") &&
                std::strcmp(std::getenv("CLOUDSLLM_DSA"),"fused")==0;
    bool softmax = std::getenv("CLOUDSLLM_DSA") &&
                   std::strcmp(std::getenv("CLOUDSLLM_DSA"),"softmax")==0;
    bool tiled = std::getenv("CLOUDSLLM_TILED_INDEX") &&
                 std::strcmp(std::getenv("CLOUDSLLM_TILED_INDEX"),"1")==0;
    int reuse = [] {
        const char* v=std::getenv("CLOUDSLLM_INDEX_REUSE");
        if (!v) return 0;
        if (std::strcmp(v,"8x16")==0) return 16;
        if (std::strcmp(v,"8")==0) return 8;
        if (std::strcmp(v,"4")==0) return 4;
        return 0;
    }();
    bool reuse_verify = std::getenv("CLOUDSLLM_INDEX_REUSE_VERIFY") &&
                        std::strcmp(std::getenv("CLOUDSLLM_INDEX_REUSE_VERIFY"),"1")==0;
    bool radix = std::getenv("CLOUDSLLM_RADIX_TOPK") &&
                 std::strcmp(std::getenv("CLOUDSLLM_RADIX_TOPK"),"1")==0;
    static constexpr size_t inbox_bytes=size_t(512)<<20;
    bool push = radix && std::getenv("CLOUDSLLM_PUSH_SCORES") &&
                std::strcmp(std::getenv("CLOUDSLLM_PUSH_SCORES"),"1")==0;
    static constexpr int slab=1024;
    // One deterministic location per logical page. Slabs are pinned only
    // on the first eviction into that region. No CPU reads of page contents.
    struct HostBlock { void* address=nullptr; uint8_t* mapped=nullptr; };
    std::vector<HostBlock> host;
    int host_pages=0;
    uint8_t* host_page(int logical,bool reading) {
        TORCH_CHECK(logical>=0 && logical<host_pages);
        int slot=logical/slab;
        auto& block=host.at(slot);
        size_t stride=size_t(layer_bytes)*layers;
        if (!block.address) {
            TORCH_CHECK(!reading,"Reading an unallocated host block");
            int n=std::min(slab,host_pages-slot*slab);
            C10_CUDA_CHECK(cudaHostAlloc(&block.address,stride*n,cudaHostAllocMapped));
            void* ptr=nullptr;
            C10_CUDA_CHECK(cudaHostGetDevicePointer(&ptr,block.address,0));
            block.mapped=static_cast<uint8_t*>(ptr);
        }
        return block.mapped+(logical%slab)*stride;
    }
    ~Impl() {
        for (auto& block:host) if (block.address) cudaFreeHost(block.address);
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
    auto bytes=size_t(layers)*p.rows*kv_dim+(p.push?p.inbox_bytes:0);
    C10_CUDA_CHECK(cudaMalloc(&p.local,bytes));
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

void PagedPool::transfer(const Tensor& moves,int host_pages,bool restore) {
    auto& p=*impl_;
    TORCH_CHECK(host_pages>0 && host_pages<=(1<<21) && moves.device().is_cpu() &&
                moves.scalar_type()==at::kInt && moves.is_contiguous() &&
                moves.dim()==2 && moves.size(1)==2 && moves.size(0)>0 && moves.size(0)<=p.rows/8);
    if (!p.host_pages) {
        p.host_pages=host_pages;
        p.host.resize((host_pages+p.slab-1)/p.slab);
    }
    TORCH_CHECK(p.host_pages==host_pages);
    auto* ids=moves.const_data_ptr<int>();
    int n=moves.size(0);
    std::vector<PageCopy> ops;
    ops.reserve(n);
    for (int i=0;i<n;++i)
        ops.push_back({p.host_page(ids[2*i+1],restore),ids[2*i],0});
    auto args=at::from_blob(ops.data(),{n,int64_t(sizeof(PageCopy))},at::kByte)
                .to(p.indices.device());
    C10_CUDA_CHECK(cloudsllm_stage(p.local,raw(p.indices),p.rows,p.layers,
                                  static_cast<const PageCopy*>(args.const_data_ptr()),n,restore,current()));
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
        const int reuse=m.steps==5 && p.reuse_verify ? 5 : m.steps>=128 ? p.reuse : 0;
        if (p.tiled && reuse && span>=32768) {
            C10_CUDA_CHECK(dcp::score_reuse(m,raw(q),raw(weights),index,
                                            scores.data_ptr<float>(),current(),reuse));
        } else {
            auto scorer=p.tiled?dcp::score_tiled:dcp::score;
            C10_CUDA_CHECK(scorer(m,raw(q),raw(weights),index,scores.data_ptr<float>(),current()));
        }
        timing::mark(timing::Stage::index);
        Tensor global;
        const float* candidates=nullptr;
        if (p.push && scores.nbytes()<=p.inbox_bytes) {
            if (timing::active && !number_) timing::sample_bounds(lengths);
            ScorePeers recipients{};
            size_t base=size_t(p.layers)*p.rows*kv_dim;
            for (int i=0;i<ranks;++i)
                recipients.data[i]=reinterpret_cast<float*>(p.peers[i]+base);
            C10_CUDA_CHECK(cloudsllm_push_scores(m,scores.const_data_ptr<float>(),recipients,current()));
            auto gate=at::ones({1},pages.options());
            p.group->reduce(gate);
            candidates=recipients.data[rank];
        } else {
            global=p.group->exchange(scores);
            candidates=global.const_data_ptr<float>();
        }
        scores=Tensor();
        timing::mark(timing::Stage::exchange);
        if (p.radix) {
            auto bytes=cloudsllm_select_workspace(n,m.local_span);
            TORCH_CHECK(bytes>0);
            auto work=at::empty({int64_t(bytes)},pages.options().dtype(at::kByte));
            ids=at::empty({n,count},pages.options().dtype(at::kLong));
            C10_CUDA_CHECK(cloudsllm_select_rows(m,candidates,n,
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
        auto input=absorbed.narrow(0,start,tile);
        auto output=context.narrow(0,start,tile);
        auto mask=invalid.narrow(0,start,tile);
        if (p.fuse) {
            C10_CUDA_CHECK(compact_attention(raw(input),raw(selected),mask.data_ptr<bool>(),
                                             raw(output),tile,count,current()));
        } else {
            auto probs=at::bmm(input,selected.transpose(1,2));
            if (p.softmax) {
                C10_CUDA_CHECK(compact_softmax(raw(probs),mask.data_ptr<bool>(),tile,count,current()));
            } else {
                auto attn=probs.to(at::kFloat);
                auto masked=mask.unsqueeze(1);
                attn.mul_(1.0/std::sqrt(192.)).masked_fill_(masked,-INFINITY);
                probs=at::softmax(attn,-1).masked_fill_(masked,0).to(at::kBFloat16);
            }
            at::bmm_out(output,probs,selected.narrow(2,0,512));
        }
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
