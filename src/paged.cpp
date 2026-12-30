#include "cloudsllm/paged.hpp"
#include "cloudsllm/dcp.cuh"
#include "cloudsllm/residual3.cuh"
#include "dcp_local4.cuh"
#include "cloudsllm/select.cuh"
#include "cloudsllm/stripe7.hpp"
#include "cloudsllm/stage.cuh"
#include "cloudsllm/compact_attention.cuh"
#include "index3.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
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
#ifdef CLOUDSLLM_USE_FLASHINFER
#include "mla4.h"
#include "mla4_pack.cuh"
#endif
#include <dlfcn.h>
#include <string>

namespace cloudsllm {
using at::Tensor;
using namespace dcp;
namespace {
cudaStream_t current() { return c10::cuda::getCurrentCUDAStream().stream(); }
bf* raw(const Tensor& t) {
    TORCH_CHECK(t.is_contiguous());
    return reinterpret_cast<bf*>(t.data_ptr<at::BFloat16>());
}

bool enabled3(const char* name) {
    const char* value=std::getenv(name);
    return value && std::strcmp(value,"1")==0;
}

#ifdef CLOUDSLLM_USE_FLASHINFER
// INDEX3 puts all valid IDs ahead of the -1 tail, including PICK3's exact
// fallback for short rows. This property does not hold for ATen unsorted topk.
Tensor sparse_mla4(Parallel& group,Layout m,const Tensor& lengths,
                   const Tensor& q,const Tensor& ids,bool audit,
                   const Tensor& nope,const Tensor& full,bool pack) {
    static const auto call=[] {
        auto dir=std::getenv("CLOUDSLLM_FI_LIB");
        TORCH_CHECK(dir && *dir,"MLA4 needs CLOUDSLLM_FI_LIB");
        auto lib=dlopen((std::string(dir)+"/mla4.so").c_str(),RTLD_NOW|RTLD_GLOBAL);
        TORCH_CHECK(lib,"Cannot load MLA4 adapter: ",dlerror());
        auto fn=reinterpret_cast<decltype(&cloudsllm_mla4)>(dlsym(lib,"cloudsllm_mla4"));
        TORCH_CHECK(fn,"Missing cloudsllm_mla4");
        return fn;
    }();
    const int n=m.steps/ranks;
    TORCH_CHECK(full.is_contiguous() && full.scalar_type()==at::kBFloat16 &&
                ids.is_contiguous() && ids.scalar_type()==at::kLong);
    auto bytes=full.options().dtype(at::kByte);
    Tensor q8;
    if(pack) {
        TORCH_CHECK(nope.transpose(0,1).is_contiguous() && nope.scalar_type()==at::kBFloat16);
        q8=at::empty({n,128,576},bytes);
        C10_CUDA_CHECK(cloudsllm_mla4_pack(nope.const_data_ptr(),full.const_data_ptr(),
                                           q8.data_ptr(),n,current()));
    }
    if(!pack || audit) {
        auto old=at::zeros({n,128,576},bytes);
        old.view(at::kFloat8_e4m3fn).narrow(1,0,96).copy_(q.clamp(-448.,448.));
        if(!pack)q8=old;
        else {
            auto diff=group.gather(q8.ne(old).sum().reshape({1})).sum().item<int64_t>();
            TORCH_CHECK(!diff,"MLA4 packed Q differs by ",diff," bytes");
            if(!m.rank)std::fprintf(stderr,"mla4_pack_audit t=%d bytes=%lld exact=1\n",
                m.steps,static_cast<long long>(q8.numel())*ranks);
        }
    }
    auto positions=ids.to(at::kInt);
    auto seq=at::arange(n,lengths.options()).add_(lengths.reshape({1}))
               .add_(m.rank*n+1).clamp_max_(top_k);
    if(audit) {
        auto valid=at::arange(top_k,lengths.options()).lt(seq.unsqueeze(1));
        auto bad=valid.ne(positions.ge(0)).logical_or(positions.ge(m.local_span*ranks));
        auto errors=group.gather(bad.sum().reshape({1}));
        TORCH_CHECK(!errors.sum().item<int64_t>(),"MLA4 needs valid IDs before the -1 tail");
    }
    auto out=at::empty({n,128,512},full.options());
    auto scratch=at::empty({Mla4::scratch_bytes},bytes);
    auto counter=at::zeros({n*128},lengths.options());
    int device=full.get_device(),sms=0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device));
    Mla4 args{current(),q8.data_ptr(),group.stage3(),positions.data_ptr<int>(),
              seq.data_ptr<int>(),out.data_ptr(),scratch.data_ptr(),counter.data_ptr<int>(),
              device,sms,n,m.local_span*ranks};
    const char* err=call(&args);
    TORCH_CHECK(!err,"MLA4 sparse attention: ",err?err:"");
    C10_CUDA_CHECK(cudaGetLastError());
    return out.narrow(1,0,96);
}

// Untimed real-input comparison: same IDs and FP8 cache, but BF16 Q and
// materialized BF16 attention on the reference side (not a bitwise oracle).
void audit_mla4(Parallel& group,int number,Layout m,const Tensor& out,const Tensor& ref) {
    auto a=out.to(at::kFloat), b=ref.to(at::kFloat), d=a-b;
    auto stats=at::stack({(a*a).sum(),(b*b).sum(),(a*b).sum(),(d*d).sum(),d.abs().max()});
    auto all=group.gather(stats).cpu();
    TORCH_CHECK(all.isfinite().all().item<bool>(),"MLA4 non-finite context at layer ",number);
    if(!m.rank) {
        auto v=all.sum({0},false);
        double aa=v[0].item<double>(),bb=v[1].item<double>();
        double cos=v[2].item<double>()/std::sqrt(std::max(1e-30,aa*bb));
        double rel=std::sqrt(v[3].item<double>()/std::max(1e-30,bb));
        std::fprintf(stderr,
            "mla4_audit {\"layer\":%d,\"steps\":%d,\"padded\":%d,\"valid_prefix\":true,"
            "\"context_cos\":%.9f,\"rel_l2\":%.9f,\"max_abs\":%.9f}\n",
            number,m.steps,m.local_span*ranks,cos,rel,all.select(1,4).max().item<double>());
    }
}
#endif

// Untimed diagnostic: compare eight real queries per rank to the original
// BF16 scorer. The same *local* projections, persistent pages and causal
// lengths are used for both paths. Never export activations or token IDs.
void audit3(Parallel& group,Layout m,const Tensor& pages,const Tensor& lengths,
            const bf* index,const Tensor& q,const Tensor& gates,const Tensor& scores,
            const Tensor& ids,int number) {
    constexpr int rows=8;
    const int n=m.steps/ranks, offset=(n-rows)/2;
    auto qs=group.gather(q.narrow(0,offset,rows));
    auto ws=group.gather(gates.narrow(0,offset,rows));
    auto tables=pages.repeat({ranks,1});
    auto starts=lengths.reshape({1})+at::arange(ranks,lengths.options())*n+offset;
    Layout ref{tables.data_ptr<int>(),starts.data_ptr<int>(),m.columns,ranks,
               rows,m.rows,m.local_span,m.rank};
    auto tmp=at::empty({ranks,rows,m.local_span},scores.options());
    C10_CUDA_CHECK(dcp::score_tiled(ref,raw(qs),raw(ws),index,tmp.data_ptr<float>(),current()));
    auto base=group.exchange(tmp).transpose(0,1).contiguous().view({rows,-1});
    auto test=scores.narrow(1,offset,rows).transpose(0,1).contiguous().view({rows,-1});
    auto chosen=ids.narrow(0,offset,rows);
    auto cutoff=std::get<0>(test.topk(top_k,-1,true,true));
    auto safe=chosen.clamp(0,base.size(1)-1);
    auto picked=test.gather(1,safe).masked_fill(chosen<0,-INFINITY);
    auto sorted=std::get<0>(chosen.sort(-1));
    auto above=sorted.narrow(1,1,top_k-1);
    auto below=sorted.narrow(1,0,top_k-1);
    auto keep=base.isfinite();
    auto good=keep.logical_or(base.isneginf()).all()
        .logical_and(keep.eq(test.isfinite()).all())
        .logical_and(test.isneginf().eq(base.isneginf()).all())
        .logical_and(chosen.ge(-1).logical_and(chosen.lt(base.size(1))).all())
        .logical_and(above.gt(below).logical_or(above.eq(-1)).all())
        .logical_and(std::get<0>(picked.sort(-1,true)).eq(cutoff).all());
    auto [values,positions]=base.topk(top_k,-1,true,false);
    auto defined=values.isfinite().to(at::kFloat);
    auto membership=at::zeros_like(base).scatter_(1,positions,defined);
    auto hits=membership.gather(1,safe).masked_fill(chosen<0,0).sum({1},false);
    auto coverage=hits/defined.sum({1},false).clamp_min(1);
    auto masked=keep.logical_not();
    auto err=(test-base).masked_fill(masked,0);
    auto den=base.masked_fill(masked,0);
    auto stats=at::stack({good.to(at::kFloat),hits.sum(),defined.sum(),coverage.min(),
                          (err*err).sum(),(den*den).sum()});
    auto all=group.gather(stats).cpu();
    TORCH_CHECK(all.select(1,0).min().item<float>()==1,
                "index3 audit: invalid mask, positions or cutoff at index layer ",number);
    if(!m.rank) {
        auto sums=all.sum({0},false);
        double rel=std::sqrt(sums[4].item<double>()/std::max(sums[5].item<double>(),1.e-30));
        std::fprintf(stderr,
            "index3_audit {\"layer\":%d,\"steps\":%d,\"sample_rows\":%d,\"topk_exact\":true,"
            "\"hits\":%.0f,\"valid\":%.0f,\"min_overlap\":%.8f,\"score_rel_l2\":%.8f}\n",
            number,m.steps,ranks*rows,sums[1].item<double>(),sums[2].item<double>(),
            all.select(1,3).min().item<double>(),rel);
    }
}

// Untimed diagnostic on the actual FP8 matrix. Before reusing its scratch
// on the same stream, consume the new selector's per-row counts and flags.
// The old IDs are only a reference; attention still receives the new IDs.
void audit_pick3(Parallel& group,Layout m,const Tensor& scores,const Tensor& ids,
                 Tensor& work,int number) {
    int n=m.steps/ranks;
    auto words=work.view(at::kInt);
    auto fallback=words.narrow(0,0,2*n).view({n,2}).select(1,1);
    auto counts=words.narrow(0,2*n,n);
    auto low=counts.lt(top_k), high=counts.gt(index4_cap);
    auto bounds=fallback.ne(low.logical_or(high)).sum();
    auto short_rows=low.sum(), overflow=high.sum();
    auto ref=at::empty_like(ids);
    C10_CUDA_CHECK(index3_select(m,scores.const_data_ptr<float>(),ref.data_ptr<int64_t>(),
                                 work.data_ptr(),work.nbytes(),current()));
    auto stats=at::stack({bounds,ids.ne(ref).sum(),short_rows,overflow});
    auto totals=group.gather(stats).sum({0},false).cpu();
    auto v=totals.const_data_ptr<int64_t>();
    TORCH_CHECK(!v[0] && !v[1],"pick3: inconsistent fallback flags (",v[0],
                ") or changed ID order (",v[1],") at index layer ",number);
    if(!m.rank) {
        std::fprintf(stderr,
            "pick3_audit {\"layer\":%d,\"steps\":%d,\"span\":%d,\"ids\":%d,"
            "\"ordered_exact\":true,\"short\":%d,\"overflow\":%d,\"fallback_rate\":%.8f}\n",
            number,m.steps,m.local_span*ranks,m.steps*top_k,
            int(v[2]),int(v[3]),double(v[2]+v[3])/m.steps);
    }
}

// As with MLA4, load once, before the first timed iteration. No process-wide
// symbol export: a running DeepGEMM JIT must not collide with this variant.
auto load_score5() {
    static const auto fn=[] {
        auto file=std::getenv("CLOUDSLLM_SCORE5_LIB");
        auto dir=std::getenv("CLOUDSLLM_FI_LIB");
        TORCH_CHECK((file && *file) || (dir && *dir),
                    "Set CLOUDSLLM_SCORE5_LIB to the SCORE5=1 build of score5.so");
        std::string path=(file && *file)?file:std::string(dir)+"/score5.so";
        auto lib=dlopen(path.c_str(),RTLD_NOW|RTLD_LOCAL);
        TORCH_CHECK(lib,"Cannot open ",path,": ",dlerror());
        auto score=reinterpret_cast<decltype(&index5_score)>(dlsym(lib,"index5_score"));
        TORCH_CHECK(score,"Missing index5_score in ",path);
        return score;
    }();
    return fn;
}

// Untimed shadow pass. Reconstruct the original panel using the same BF16
// projections and page table, then compare all FP32 bits, including masks.
// Slice the reference to avoid doubling a 4 GiB logits allocation.
void audit_score5(Parallel& group,Layout m,const Tensor& q,const Tensor& gates,
                  const bf* index,const Tensor& q8,const Tensor& w,const Tensor& scores,
                  const Tensor& lengths,int number) {
    auto oldq=at::empty_like(q8),oldw=at::empty_like(w);
    auto local=at::empty({m.local_span,index3_bytes},q8.options());
    C10_CUDA_CHECK(index3_pack(m,raw(q),raw(gates),index,oldq.data_ptr<uint8_t>(),
                              oldw.data_ptr<float>(),local.data_ptr<uint8_t>(),0,current()));
    auto all=group.gather(local);
    auto diff=q8.ne(oldq).sum()+w.view(at::kInt).ne(oldw.view(at::kInt)).sum();
    const int n=m.steps/ranks, part=std::min(n,512);
    auto ref=at::empty({ranks,part,m.local_span},scores.options());
    for(int i=0;i<n;i+=part) {
        auto shift=lengths+(m.rank*(n-part)+i);
        Layout check=m;
        check.steps=part*ranks;
        check.lengths=shift.data_ptr<int>();
        C10_CUDA_CHECK(index3_score(check,oldq.data_ptr<uint8_t>()+i*num_heads*index_dim,
                                   oldw.data_ptr<float>()+i*num_heads,all.data_ptr<uint8_t>(),
                                   ref.data_ptr<float>(),current()));
        diff.add_(scores.narrow(1,i,part).view(at::kInt).ne(ref.view(at::kInt)).sum());
    }
    auto bad=group.gather(diff.reshape({1})).sum().item<int64_t>();
    TORCH_CHECK(!bad,"SCORE5 changed ",bad," elements at index layer ",number);
    if(!m.rank)std::fprintf(stderr,"score5_audit {\"layer\":%d,\"steps\":%d,\"span\":%d,"
        "\"scores\":%lld,\"bits_exact\":true}\n",number,m.steps,ranks*m.local_span,
        static_cast<long long>(scores.numel())*ranks);
}

// The index panel is dead after the SCORE5 release gate. Only borrow the
// input region, never the residual output or the monotonic signal slots.
namespace r3=residual3;
constexpr size_t kv4_capacity=size_t(r3::wide_rows)*(r3::latent+r3::hidden)*sizeof(bf);
static_assert(kv4_capacity>=size_t(index3_max_span)*kv_dim && ranks==8);

// One lane per page pool. Only the capped page kernel runs here; all
// collectives and tensor allocations stay on the model stream.
struct Kv6Lane {
    cudaStream_t side{};
    cudaEvent_t ready{},done{};
    Kv6Lane()=default;
    Kv6Lane(const Kv6Lane&)=delete;
    Kv6Lane& operator=(const Kv6Lane&)=delete;
    ~Kv6Lane() {
        if(done) cudaEventDestroy(done);
        if(ready) cudaEventDestroy(ready);
        if(side) cudaStreamDestroy(side);
    }
    static Kv6Lane* acquire(std::unique_ptr<Kv6Lane>& cache) {
        // Recheck after eager warm-up. Never use or create a side stream
        // during capture; the original serial publication stays graph-safe.
        cudaStreamCaptureStatus status;
        C10_CUDA_CHECK(cudaStreamIsCapturing(current(),&status));
        if(status!=cudaStreamCaptureStatusNone)return nullptr;
        if(!cache) {
            auto fresh=std::make_unique<Kv6Lane>();
            C10_CUDA_CHECK(cudaStreamCreateWithPriority(&fresh->side,cudaStreamNonBlocking,-1));
            C10_CUDA_CHECK(cudaEventCreateWithFlags(&fresh->ready,cudaEventDisableTiming));
            C10_CUDA_CHECK(cudaEventCreateWithFlags(&fresh->done,cudaEventDisableTiming));
            cache=std::move(fresh);
        }
        return cache.get();
    }
    template<class Select>
    void run(Parallel& group,Layout m,const uint8_t* src,Select&& select) {
        auto main=current();
        auto mc=static_cast<uint8_t*>(group.multicast3());
        // Move the original pre-publication gate ahead of PICK3, keeping
        // the number and order of TP8 gates identical to the serial path.
        group.fence3();
        C10_CUDA_CHECK(cudaEventRecord(ready,main));
        C10_CUDA_CHECK(cudaStreamWaitEvent(side,ready,0));
        try {
            C10_CUDA_CHECK(dcp6_publish(m,src,mc,kv4_capacity,side));
            C10_CUDA_CHECK(cudaEventRecord(done,side));
            select();
            C10_CUDA_CHECK(cudaStreamWaitEvent(main,done,0));
        } catch (...) {
            // Do not let pages/lengths expire while the publisher reads them.
            (void)cudaStreamSynchronize(side);
            throw;
        }
        group.fence3(); // All owners visible, including the last remote store.
    }
};

// Compare the entire candidate panel without replacing it: each rank
// builds its legacy shard locally and NCCL supplies the seven peer shards.
void audit_kv6(Parallel& group,Layout m,const uint8_t* src,int number) {
    const int64_t owned=int64_t(m.local_span)*kv_dim;
    auto data=group.storage3().view(at::kByte).narrow(0,0,ranks*owned);
    auto tmp=at::empty_like(data);
    C10_CUDA_CHECK(dcp4_publish(m,src,tmp.data_ptr<uint8_t>(),tmp.nbytes(),0,current()));
    auto ref=group.gather(tmp.narrow(0,m.rank*owned,owned)).flatten();
    auto wrong=group.gather(ref.ne(data).sum().reshape({1})).sum().item<int64_t>();
    TORCH_CHECK(!wrong,"KV6 changed ",wrong," bytes at index layer ",number);
    if(!m.rank)
        std::fprintf(stderr,"kv6_audit {\"layer\":%d,\"steps\":%d,\"span\":%d,"
            "\"bytes_per_rank\":%lld,\"kv_exact\":true,\"ordered_ids_exact\":true}\n",
            number,m.steps,ranks*m.local_span,static_cast<long long>(ranks*owned));
}

struct Retrieval { Tensor ids; bool kv_ready; };

// Each rank already owns a contiguous group of queries at compact_attention.
// Project just those rows and deliver *keys* to that owner instead of scores.
// Parallel::gather and multicast both finish all stores before peer KV reads.
Retrieval retrieve3(Parallel& group,Layout m,const bf* index,const Tensor& x,
                    const Tensor& qa,const Tensor& wq,const Tensor& mix,int number,
                    const Tensor& pages,const Tensor& lengths,bool audit,
                    const uint8_t* kv6_src,std::unique_ptr<Kv6Lane>& cache) {
    const int n=m.steps/ranks, first=m.rank*n;
    TORCH_CHECK(index3_panel(m),"Invalid FP8 DCP query or key panel");
    const bool pick3=enabled3("CLOUDSLLM_PICK3") && index4_available();
    const bool multicast=group.multicast3() && !enabled3("CLOUDSLLM_INDEX3_NCCL");
    const bool fast=multicast && index5_panel(m) && enabled3("CLOUDSLLM_SCORE5");
    auto* lane=kv6_src && fast && pick3 ? Kv6Lane::acquire(cache) : nullptr;
    const bool check_kv6=lane && enabled3("CLOUDSLLM_KV6_AUDIT");
    const bool check_pick=pick3 && (check_kv6 || enabled3("CLOUDSLLM_PICK3_AUDIT"));
    const auto legacy_bytes=cloudsllm_select_workspace(n,m.local_span);
    TORCH_CHECK(legacy_bytes,"Invalid index selector workspace");
    // The adaptive kernel reserves a fixed 64 KiB per query regardless
    // of prefix length. Only a shadow pass needs the legacy radix buffers.
    const size_t size=pick3 && !check_pick ? index3_scratch*n :
        std::max(index3_scratch*n,legacy_bytes);
    auto q=at::mm(qa.narrow(0,first,n),wq.t());
    auto gates=at::mm(x.narrow(0,first,n),mix.t());
    TORCH_CHECK(q.numel()==n*num_heads*index_dim && gates.numel()==n*num_heads);
    auto bytes=x.options().dtype(at::kByte);
    auto floats=x.options().dtype(at::kFloat);
    auto q8=at::empty({n,num_heads,index_dim},bytes);
    auto w=at::empty({n,num_heads},floats);
    auto scores=at::empty({ranks,n,m.local_span},floats);
    auto ids=at::empty({n,top_k},x.options().dtype(at::kLong));
    if(multicast)TORCH_CHECK(group.storage3().nbytes()>=
        size_t(ranks)*m.local_span*index3_bytes,"DCP multicast panel too small");
    Tensor local,all;
    if(!multicast)local=at::empty({m.local_span,index3_bytes},bytes);
    auto dst=multicast?static_cast<uint8_t*>(group.multicast3()):local.data_ptr<uint8_t>();
    auto pack=fast?index5_pack:index3_pack;
    auto score=fast?load_score5():index3_score;
    if(multicast)group.fence3();
    C10_CUDA_CHECK(pack(m,raw(q),raw(gates),index,q8.data_ptr<uint8_t>(),
                              w.data_ptr<float>(),dst,multicast,current()));
    if(multicast)group.fence3();
    else all=group.gather(local);
    timing::mark(timing::Stage::exchange);
    auto panel=multicast?static_cast<uint8_t*>(group.stage3()):all.data_ptr<uint8_t>();
    C10_CUDA_CHECK(score(m,q8.data_ptr<uint8_t>(),w.data_ptr<float>(),panel,
                               scores.data_ptr<float>(),current()));
    if(multicast)group.fence3();
    timing::mark(timing::Stage::index);
    if(fast && enabled3("CLOUDSLLM_SCORE5_AUDIT"))
        audit_score5(group,m,q,gates,index,q8,w,scores,lengths,number);
    auto scratch=at::empty({int64_t(size)},bytes);
    auto select_rows=pick3?index4_select:index3_select;
    auto select=[&] {
        C10_CUDA_CHECK(select_rows(m,scores.data_ptr<float>(),ids.data_ptr<int64_t>(),
                                   scratch.data_ptr(),size,current()));
    };
    if(lane)lane->run(group,m,kv6_src,select);
    else select();
    if(check_pick)
        audit_pick3(group,m,scores,ids,scratch,number);
    if(check_kv6)audit_kv6(group,m,kv6_src,number);
    if(audit)audit3(group,m,pages,lengths,index,q,gates,scores,ids,number);
    if(!number && !m.rank && enabled3("CLOUDSLLM_INDEX3_TRACE")) {
        std::fprintf(stderr,"index3 fp8 t=%d padded=%d transport=%s\n",
                     m.steps,m.local_span*ranks,multicast?"multicast":"nccl");
        if(fast)std::fprintf(stderr,"score5 dcp t=%d padded=%d\n",m.steps,m.local_span*ranks);
        if(pick3)std::fprintf(stderr,"pick3 adaptive t=%d padded=%d\n",m.steps,m.local_span*ranks);
    }
    return {ids,lane!=nullptr};
}
}

struct PagedPool::Impl {
    std::shared_ptr<Parallel> group;
    std::unique_ptr<Kv6Lane> kv6;
    unsigned kv6_logged=0;
    int rows, layers;
    uint8_t* local = nullptr;
    std::array<uint8_t*,ranks> peers{};
    Tensor indices;
    std::array<bool,24> audited3{};
    bool fuse = std::getenv("CLOUDSLLM_DSA") &&
                std::strcmp(std::getenv("CLOUDSLLM_DSA"),"fused")==0;
    bool softmax = std::getenv("CLOUDSLLM_DSA") &&
                   std::strcmp(std::getenv("CLOUDSLLM_DSA"),"softmax")==0;
    bool tiled = std::getenv("CLOUDSLLM_TILED_INDEX") &&
                 std::strcmp(std::getenv("CLOUDSLLM_TILED_INDEX"),"1")==0;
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
                      int span, const Tensor& x, const Tensor& qa, const Tensor& kv,
                      bool verify5) const {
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
    const bool wide_rows=rows==8192 || rows==16384;
    const bool local_slot=b==1 && (wide_rows || rows==2048 || rows==4096) &&
        span<=index3_max_span && count==top_k && enabled3("CLOUDSLLM_WIDE4") &&
        enabled3("CLOUDSLLM_LOCAL_KV4") && p.group->multicast3() &&
        p.group->storage3().numel()==r3::buffer_elems(r3::wide_rows);
    const bool wide_local=local_slot && wide_rows;
    bool kv_ready=false;
    bool striped=false;
    Tensor ids;
    [[maybe_unused]] bool prefix_ids=false;
    if (span<=top_k) {
        // Every causal key fits. Skip query scores but synchronize after
        // stores, before reading the other ranks' KV over IPC.
        ids=at::empty({n,count},pages.options().dtype(at::kLong));
        C10_CUDA_CHECK(dcp::enumerate(m,first,n,count,ids.data_ptr<int64_t>(),current()));
        // Exactly 2048 with an empty prefix: enumerate writes all valid
        // chronological IDs first and then -1, using L=256 per owner.
        prefix_ids=rows==top_k && span==top_k;
        auto barrier=at::ones({1},pages.options());
        timing::mark(timing::Stage::index);
        p.group->reduce(barrier);
        timing::mark(timing::Stage::exchange);
    } else if (b==1 && index3_steps(rows) && span<=index3_max_span &&
               enabled3("CLOUDSLLM_INDEX3")) {
        // The temporary panel is padded to a 128-key TMA tile per rank.
        // Encode and consume IDs with this same stride. Physical pages and
        // KV / index state have already been written in their usual layout.
        m.local_span=((m.local_span+127)/128)*128;
        bool audit=!p.audited3[number_] && enabled3("CLOUDSLLM_INDEX3_AUDIT");
        const auto* src=wide_local && enabled3("CLOUDSLLM_KV6") ? p.local+offset : nullptr;
        auto selected=retrieve3(*p.group,m,index,x,qa,wq_,mix_,number_,pages,lengths,audit,src,p.kv6);
        ids=std::move(selected.ids);
        kv_ready=selected.kv_ready;
        prefix_ids=true; // Both selectors put strictly higher scores before ties.
        if(audit)p.audited3[number_]=true;
    } else {
        auto scores=at::empty({ranks,n,m.local_span},x.options().dtype(at::kFloat));
        auto q=at::mm(qa,wq_.t());
        auto weights=at::mm(x,mix_.t());
        // Only bounded push + radix agree on the exact prefix to send.
        // A trimmed buffer must never reach the dense all-to-all fallback.
        const bool pushed=p.push && scores.nbytes()<=p.inbox_bytes;
        const bool eligible=stripe7::eligible(verify5,b,m.steps,span,p.tiled,pushed);
        striped=eligible && enabled3("CLOUDSLLM_STRIPE7");
        const bool trim=eligible && enabled3("CLOUDSLLM_TRIM7");
        if (!number_ && !rank && (trim || striped)) {
            static thread_local unsigned seen=0;
            const unsigned bit=1u<<(int(trim)*2+int(striped));
            if (!(seen&bit)) {
                seen|=bit;
                std::fprintf(stderr,"[dcp7] B=%d T=5 span=%d stripe=%d trim=%d\n",
                             b,span,int(striped),int(trim));
            }
        }
        auto scorer=trim?dcp::score_trim7:p.tiled?dcp::score_tiled:dcp::score;
        C10_CUDA_CHECK(scorer(m,raw(q),raw(weights),index,scores.data_ptr<float>(),current()));
        timing::mark(timing::Stage::index);
        Tensor global;
        const float* candidates=nullptr;
        if (pushed) {
            if (timing::active && !number_) timing::sample_bounds(lengths);
            ScorePeers recipients{};
            size_t base=size_t(p.layers)*p.rows*kv_dim;
            for (int i=0;i<ranks;++i)
                recipients.data[i]=reinterpret_cast<float*>(p.peers[i]+base);
            auto push=striped?dcp::push_stripe7:cloudsllm_push_scores;
            C10_CUDA_CHECK(push(m,scores.const_data_ptr<float>(),recipients,current()));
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
            auto select=striped?dcp::select_stripe7:cloudsllm_select_rows;
            C10_CUDA_CHECK(select(m,candidates,n,ids.data_ptr<int64_t>(),work.data_ptr(),bytes,current()));
        } else {
            auto transposed=global.transpose(0,1).contiguous().view({n,-1});
            global=Tensor();
            auto [best,positions]=transposed.topk(count,-1,true,false);
            ids=positions.masked_fill_(best.isneginf(),-1);
        }
    }
    auto invalid=ids<0;
    timing::mark(timing::Stage::topk);
    bool small4=false;
#ifdef CLOUDSLLM_USE_FLASHINFER
    // Never rely on the fallback's unsorted ATen topk to put -1 last.
    small4=b==1 && (rows==2048 || rows==4096) && prefix_ids && span>=rows &&
           Mla4::small(n);
#endif
    const bool local4=wide_local || (local_slot && small4);
    const bool check4=local4 && enabled3("CLOUDSLLM_LOCAL_KV4_AUDIT");
    Tensor mismatch;
    if(local4) {
        if(check4)mismatch=at::zeros({1},pages.options());
        if(!kv_ready) {
            p.group->fence3();
            C10_CUDA_CHECK(dcp::dcp4_publish(m,p.local+offset,
                static_cast<uint8_t*>(p.group->multicast3()),kv4_capacity,1,current()));
            p.group->fence3();
        }
        if(!number_ && !rank) {
            const unsigned bit=rows==16384 ? 2u : 1u;
            if(kv_ready && !(p.kv6_logged&bit)) {
                p.kv6_logged|=bit;
                std::fprintf(stderr,"[kv6] T=%d blocks=8 padded=%d\n",rows,m.local_span*ranks);
            }
            if(enabled3("CLOUDSLLM_INDEX3_TRACE"))
                std::fprintf(stderr,"local_kv4 multicast t=%d padded=%d kv6=%d\n",
                             rows,m.local_span*ranks,int(kv_ready));
        }
    }
    // Multiply q_nope by Wk before reading compact keys. The 64 unrotated
    // channels stay in the dot product; softmax still uses sqrt(192).
    Tensor query_input;
    if (striped) {
        auto part=qa.slice(0,rank,rows,ranks);
        if (part.size(0)==n) query_input=part.contiguous();
        else {
            query_input=at::zeros({n,qa.size(1)},qa.options());
            query_input.narrow(0,0,part.size(0)).copy_(part);
        }
    } else if (first+n <= rows) query_input = qa.narrow(0,first,n);
    else {
        query_input = at::zeros({n,qa.size(1)},qa.options());
        if (first < rows) query_input.narrow(0,0,rows-first).copy_(qa.narrow(0,first,rows-first));
    }
    auto full_q = at::mm(query_input,query_.t()).view({n,96,192});
    auto q_nope = at::bmm(full_q.narrow(2,0,128).transpose(0,1),keys_).transpose(0,1);
    Tensor absorbed;
    Peers readers{};
    for (int i=0; i<ranks; ++i) readers.kv[i] = p.peers[i]+offset;
    Tensor context, fast;
    bool reference=true;
#ifdef CLOUDSLLM_USE_FLASHINFER
    if(local4 && enabled3("CLOUDSLLM_INDEX3") && enabled3("CLOUDSLLM_MLA4")) {
        reference=check4 || enabled3("CLOUDSLLM_MLA4_AUDIT");
        bool pack=enabled3("CLOUDSLLM_MLA4_PACK");
        if(!pack || reference)absorbed=at::cat({q_nope,full_q.narrow(2,128,64)},2);
        fast=sparse_mla4(*p.group,m,lengths,absorbed,ids,reference,q_nope,full_q,pack);
        if(!number_ && !rank && enabled3("CLOUDSLLM_INDEX3_TRACE"))
            std::fprintf(stderr,"mla4 trtllm-gen fp8 q=128 t=%d padded=%d pack=%d\n",
                         rows,m.local_span*ranks,int(pack));
    }
#endif
    if(reference) {
        if(!absorbed.defined())absorbed=at::cat({q_nope,full_q.narrow(2,128,64)},2);
        context=at::empty({n,96,512},x.options());
    }
    for (int start=0; reference && start<n; start+=256) {
        int tile = std::min(n-start,256);
        auto selected = at::empty({tile,count,kv_dim},x.options());
        auto positions=ids.data_ptr<int64_t>()+start*count;
        if(local4) {
            Tensor ref;
            if(check4) {
                ref=at::empty_like(selected);
                C10_CUDA_CHECK(dcp::gather(m,readers,positions,count,first+start,tile,
                                           raw(ref),current()));
            }
            C10_CUDA_CHECK(dcp::dcp4_gather(m,static_cast<const uint8_t*>(p.group->stage3()),
                positions,count,first+start,tile,raw(selected),check4?raw(ref):nullptr,
                check4?mismatch.data_ptr<int>():nullptr,current()));
        } else if (striped) {
            // B<=48 implies n<=30; there is no second attention tile.
            C10_CUDA_CHECK(dcp::gather_stripe7(m,readers,positions,tile,raw(selected),current()));
        } else {
            C10_CUDA_CHECK(dcp::gather(m,readers,positions,count,first+start,tile,
                                       raw(selected),current()));
        }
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
    if(local4)p.group->fence3();
#ifdef CLOUDSLLM_USE_FLASHINFER
    if(fast.defined()) {
        if(reference)audit_mla4(*p.group,number_,m,fast,context);
        context=fast;
    }
#endif
    if(check4) {
        p.group->reduce(mismatch);
        TORCH_CHECK(!mismatch.item<int>(),"local_kv4: gather differs from IPC at layer ",number_);
        if(!rank)std::fprintf(stderr,
            "local_kv4_audit {\"layer\":%d,\"steps\":%d,\"padded\":%d,"
            "\"ids\":%d,\"bf16_bytes\":%llu,\"exact\":true}\n",
            number_,rows,m.local_span*ranks,rows*count,2ull*rows*count*kv_dim);
    }
    // Each rank consumes only 12 of the 96 heads. Route disjoint slices
    // instead of gathering and discarding seven eighths of the output.
    auto result=at::bmm(context.transpose(0,1),values_).view({ranks,12,n,128})
                    .transpose(1,2).contiguous();
    timing::mark(timing::Stage::attention);
    auto received=p.group->exchange(result);
    // All-to-all returns [query owner,local query,head,dim]. Undo the
    // cyclic assignment before applying the gate in original row order.
    if (striped) received=received.transpose(0,1).contiguous();
    auto output=received.view({n*ranks,12*128}).narrow(0,0,rows);
    timing::mark(timing::Stage::gather);
    return output;
}
} // namespace cloudsllm
