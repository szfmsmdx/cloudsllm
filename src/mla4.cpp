// Host adapter for the image's pinned fmha_gen. Build as a *separate* DSO
// with hidden visibility: the MoE bridge and this one each own one FlashInfer
// cubin callback and one publisher. Reuse the existing offline cubin loader
// and DLPack context without changing or exporting the existing MoE interface.
#include "mla4.h"
#include "flashinfer/bridge.cpp"
#include <cmath>
#include <cstdlib>

namespace {
TVMFFISafeCallType open_mla4() {
    const char* package=std::getenv("CLOUDSLLM_FI_PACKAGE");
    check(package && *package,"MLA4 needs CLOUDSLLM_FI_PACKAGE");
    root=fs::canonical(fs::path(package)/"cubins");
    check(fs::is_directory(root),"expected cubin package root");
    const char* override_path=std::getenv("CLOUDSLLM_MLA4_PROVIDER");
    void* lib=load(override_path && *override_path ? override_path : MLA4_PROVIDER);
    auto op=symbol<TVMFFISafeCallType>(lib,"__tvm_ffi_trtllm_paged_attention_decode");
    publish=symbol<Publish>(lib,"FlashInferSetCurrentCubin");
    symbol<Register>(lib,"FlashInferSetCubinCallback")(cubin);
    return op;
}

// bridge.cpp's View holds at most three axes. Output and HND KV have four.
struct Heads4 {
    int64_t shape[4],stride[4];
    DLTensor tensor;
    Heads4(void* ptr,DLDataType type,int64_t rows,int64_t heads,int64_t dim)
        :shape{rows,1,heads,dim},stride{heads*dim,heads*dim,dim,1},
         tensor{ptr,{kDLCUDA,arena->device},4,type,shape,stride,0} {
        check(ptr,"null heads buffer");
    }
    ffi::TensorView get() const { return ffi::TensorView(&tensor); }
};

void run_mla4(const Mla4& a) {
    const int n=a.n;
    check((n==1024 || n==2048 || Mla4::small(n)) && a.rows>=8*n && a.rows<=524288 &&
          a.rows%64==0 && a.sm_count>0 && a.sm_count<=n*128,"bad MLA4 shape");
    static const auto op=open_mla4();
    FiRun ctx{};
    ctx.device=a.device;
    ctx.stream=a.stream;
    Context guard(ctx); // No provider allocation: caller supplies scratch + counters.
    Heads4 kv(a.kv,mx,a.rows/64,64,576), out(a.out,bf,n,128,512);
    View q(a.q,mx,{n,128,576}), ids(a.ids,i32,{n,1,2048});
    View lengths(a.lengths,i32,{n}), scratch(a.workspace,u8,{Mla4::scratch_bytes});
    View counter(a.counter,i32,{n*128});
    // Same 36 arguments as TrtllmGenMlaDecodeRunner.forward: static token
    // sparse, E4M3 Q and shared KV, BF16 output, no LSE or skipped softmax.
    // The provider applies log2(e) internally to *scalar* bmm1_scale.
    ffi::Function::InvokeExternC(nullptr,op,
        out.get(),nullptr,q.get(),kv.get(),kv.get(),scratch.get(),counter.get(),
        ids.get(),lengths.get(),1,a.rows,1.0/std::sqrt(192.0),1.0,
        -1.0,-1,0,n,-1,2048,a.sm_count,true,Mla4::scratch_bytes,
        nullptr,nullptr,nullptr,nullptr,nullptr,true,nullptr,1.0,0,0,false,
        nullptr,0,nullptr);
}
}

extern "C" __attribute__((visibility("default")))
const char* cloudsllm_mla4(Mla4* args) {
    last_error.clear();
    try {
        check(args,"null MLA4 call");
        run_mla4(*args);
    } catch(const std::exception& e) {
        if(last_error.empty())last_error=e.what();
    }
    return last_error.empty()?nullptr:last_error.c_str();
}
