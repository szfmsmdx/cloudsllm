// Optional, pinned FlashInfer 0.7.2 + apache-tvm-ffi 0.1.11 adapter.
// No Python bindings or framework symbols. One process, one current device.
// FFI argument order follows trtllm_fused_moe_kernel_launcher.cu (0.7.2).
#include "bridge.h"
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <dlfcn.h>
#if __has_include(<openssl/sha.h>)
#include <openssl/sha.h>
#else
// Allow Linux hosts with the OpenSSL 3 runtime but no development headers.
static constexpr size_t SHA256_DIGEST_LENGTH = 32;
static unsigned char* SHA256(const unsigned char* src, size_t n, unsigned char* dst) {
    using Hash = unsigned char* (*)(const unsigned char*, size_t, unsigned char*);
    static auto lib = dlopen("libcrypto.so.3", RTLD_NOW | RTLD_LOCAL);
    static auto hash = lib ? reinterpret_cast<Hash>(dlsym(lib, "SHA256")) : nullptr;
    return hash ? hash(src,n,dst) : nullptr;
}
#endif

#include <algorithm>
#include <climits>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
namespace ffi = tvm::ffi;
using Publish = void (*)(const char*, int);
using Register = void (*)(void (*)(const char*, const char*));
TVMFFISafeCallType moe = nullptr, quant = nullptr, configs = nullptr;
Publish publish = nullptr;
fs::path root;
thread_local std::string last_error;
thread_local FiRun* arena = nullptr;

void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}
template<class T> T symbol(void* dso, const char* name) {
    auto ptr = reinterpret_cast<T>(dlsym(dso, name));
    if (!ptr) throw std::runtime_error(std::string("missing symbol ") + name);
    return ptr;
}
void* load(const char* name) {
    auto ptr = dlopen(name, RTLD_NOW | RTLD_LOCAL);
    if (!ptr) throw std::runtime_error(dlerror());
    return ptr; // Stay resident for the lifetime of this worker and its CUDA context.
}

// FlashInfer requests one artifact by relative path and embedded SHA-256.
// Never fetch online, never reuse a previous callback's current_cubin on error.
void cubin(const char* name, const char* checksum) noexcept {
    publish("", 0);
    try {
        check(name && checksum, "incomplete cubin request");
        auto path = fs::canonical(root / name);
        auto rel = path.lexically_relative(root);
        check(!rel.empty() && !rel.is_absolute() && *rel.begin() != "..", "cubin outside package");
        auto size = fs::file_size(path);
        check(size > 0 && size <= INT_MAX, "invalid cubin size");
        std::vector<unsigned char> data(size);
        std::ifstream file(path, std::ios::binary);
        check(bool(file.read(reinterpret_cast<char*>(data.data()), size)), "cubin read failed");
        unsigned char hash[SHA256_DIGEST_LENGTH];
        check(SHA256(data.data(), size, hash) != nullptr, "SHA256 failed");
        std::string hex;
        for (unsigned char b : hash) {
            hex.push_back("0123456789abcdef"[b >> 4]);
            hex.push_back("0123456789abcdef"[b & 15]);
        }
        check(hex == checksum, "cubin hash mismatch");
        publish(reinterpret_cast<const char*>(data.data()), int(size));
    } catch (const std::exception& e) { last_error = e.what(); }
}

// A per-stream bump arena. Host metadata may die as soon as the launcher
// returns. Device data stay live through the subsequent async reduction.
struct Owned {
    DLManagedTensorVersioned owner{};
    int64_t shape[8]{};
    int64_t strides[8]{};
};
int allocate(DLTensor* p, DLManagedTensorVersioned** out, void* ctx,
             void (*fail)(void*, const char*, const char*)) noexcept {
    try {
        check(arena && p && p->ndim >= 0 && p->ndim <= 8 && p->device.device_type == kDLCUDA
              && p->device.device_id == arena->device, "unexpected workspace request");
        auto value = std::make_unique<Owned>();
        auto& owner = value->owner;
        owner.version = {DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION};
        owner.manager_ctx = value.get();
        owner.deleter = [](DLManagedTensorVersioned* t) { delete static_cast<Owned*>(t->manager_ctx); };
        auto& tensor = owner.dl_tensor;
        tensor = *p;
        tensor.shape = value->shape;
        tensor.strides = value->strides;
        tensor.byte_offset = 0;
        size_t count = 1;
        for (int i = p->ndim; i-- > 0;) {
            int64_t extent = p->shape[i];
            check(extent >= 0 && (!extent || count <= INT64_MAX / size_t(extent)), "workspace overflow");
            tensor.shape[i] = extent;
            tensor.strides[i] = count;
            count *= extent;
        }
        const size_t bytes = (size_t(p->dtype.lanes) * p->dtype.bits + 7) / 8;
        check(bytes && count <= (SIZE_MAX - 256) / bytes, "workspace size overflow");
        const size_t padded = ((count * bytes + 255) / 256) * 256;
        if (padded > arena->capacity - arena->used)
            throw std::runtime_error("workspace exhausted, need at least " +
                                     std::to_string(arena->used + padded) + " bytes");
        tensor.data = static_cast<char*>(arena->arena) + arena->used;
        arena->used += padded;
        *out = &value.release()->owner;
        return 0;
    } catch (const std::exception& e) {
        fail(ctx, "RuntimeError", e.what());
        return -1;
    }
}
struct Context {
    void* stream{};
    DLPackManagedTensorAllocator allocator{};
    explicit Context(FiRun& args) {
        check(!arena, "nested calls unsupported");
        TVM_FFI_CHECK_SAFE_CALL(TVMFFIEnvSetStream(kDLCUDA, args.device, args.stream, &stream));
        if (TVMFFIEnvSetDLPackManagedTensorAllocator(allocate, 0, &allocator)) {
            TVMFFIEnvSetStream(kDLCUDA, args.device, stream, nullptr);
            throw std::runtime_error("cannot install DLPack allocator");
        }
        arena = &args;
    }
    ~Context() {
        TVMFFIEnvSetDLPackManagedTensorAllocator(allocator, 0, nullptr);
        TVMFFIEnvSetStream(kDLCUDA, arena->device, stream, nullptr);
        arena = nullptr;
    }
};

// Stable shape/stride storage for TensorView. Views only live until fi_run returns.
struct View {
    int64_t shape[3]{}, stride[3]{};
    DLTensor d{};
    View(void* data, DLDataType dtype, std::initializer_list<int64_t> dimensions) {
        check(data != nullptr, "null CUDA buffer");
        d = {data, {kDLCUDA, arena->device}, int(dimensions.size()), dtype, shape, stride, 0};
        std::copy(dimensions.begin(), dimensions.end(), shape);
        int64_t step = 1;
        for (int i = d.ndim; i-- > 0;) { stride[i] = step; step *= shape[i]; }
    }
    ffi::TensorView get() const { return ffi::TensorView(&d); }
};
constexpr DLDataType bf{kDLBfloat,16,1}, fp{kDLFloat,32,1}, u8{kDLUInt,8,1},
                     mx{kDLFloat8_e4m3fn,8,1}, i32{kDLInt,32,1};

void launch(FiRun& a) {
    const bool wide_k31=a.tokens==16384 && a.precision==2 && a.route==1 && !a.deferred;
    check(moe && a.tokens > 0 && (a.tokens<=8192 || wide_k31) && (a.ep==0 || a.ep==1),
          "initialize first, provide valid EP and T=1..8192 or K31 16384");
    check(a.arena && uintptr_t(a.arena)%256 == 0 && a.capacity, "invalid CUDA arena");
    check(a.precision >= 0 && a.precision <= 2 && a.route >= 0 && a.route <= 2, "bad mode");
    check(a.tactic >= -1 && (a.tile == -1 || a.tile == 8 || a.tile == 16 ||
          a.tile == 32 || a.tile == 64 || a.tile == 128 || a.tile == 192 || a.tile == 256), "invalid tactic");
    a.partials = a.permutation = nullptr;
    a.rows = 0;
    a.used = 0;
    Context scope(a);
    int t = a.tokens;
    // route 0 = separate BF16, 1 = separate FP32, 2 = packed ids+BF16 and scratch mix.
    View ids(a.ids, i32, {t,16}), mix(a.mix, a.route == 1 ? fp : bf, {t,16});
    View w13(a.w13, u8, {448,1536,1792}), s13(a.s13, mx, {448,1536,112});
    View w2(a.w2, u8, {448,3584,384}), s2(a.s2, mx, {448,3584,24});
    View alpha(a.alpha, fp, {448}), beta(a.beta, fp, {448});
    View out(a.out, bf, {t,3584});
    // precision 0 = direct BF16, 1 = FI MXFP8 quantize BF16, 2 = prequantized MXFP8.
    View input(a.precision ? a.xq : a.x, a.precision ? mx : bf, {t,3584});
    View sf(a.precision ? a.xs : a.x, mx, {t,112});
    ffi::Optional<ffi::TensorView> scales;
    if (a.precision) scales = sf.get();
    if (a.precision == 1) {
        check(quant, "missing mxfp8_quantization_sm100.so");
        View source(a.x, bf, {t,3584}), raw(a.xs, u8, {t * 112});
        ffi::Function::InvokeExternC(nullptr, quant, source.get(), input.get(), raw.get(),
                                     2, 3584, bool(a.enable_pdl));
    }
    ffi::Array<int64_t> config{a.tile, a.tactic};
    ffi::Array<ffi::Tensor> empty;
    auto answer = ffi::Function::InvokeExternC(
        nullptr, moe, a.route == 2 ? 1 : 2, nullptr, ids.get(), mix.get(), nullptr,
        input.get(), scales, w13.get(), s13.get(), nullptr, nullptr, alpha.get(),
        beta.get(), nullptr, w2.get(), s2.get(), nullptr, nullptr, nullptr, nullptr,
        nullptr, 896, 16, 0, nullptr, nullptr, 768, a.ep * 448, 448, nullptr,
        5, !a.deferred, bool(a.enable_pdl), 10, out.get(), config, true, nullptr,
        empty, empty, false, nullptr, nullptr);
    if (a.deferred) {
        auto values = answer.cast<ffi::Array<ffi::Tensor>>();
        check(values.size() == 3, "unexpected deferred ABI");
        auto partial = values[0], permutation = values[2];
        check(partial.ndim() == 2 && partial.size(1) == 3584 && partial.dtype().code == kDLBfloat
              && partial.dtype().bits == 16 && permutation.numel() == t * 16
              && permutation.dtype().code == kDLInt && permutation.dtype().bits == 32,
              "unexpected deferred tensor shapes");
        a.partials = partial.data_ptr();
        a.permutation = permutation.data_ptr();
        a.rows = partial.size(0);
    }
}
} // namespace

extern "C" const char* fi_open(const char* moe_so, const char* cubins, const char* quant_so) {
    try {
        check(!moe && moe_so && cubins, "fi_open needs paths and may only be called once");
        root = fs::canonical(cubins);
        check(fs::is_directory(root), "expected cubin package root");
        auto* lib = load(moe_so);
        auto op = symbol<TVMFFISafeCallType>(lib, "__tvm_ffi_trtllm_fp4_block_scale_moe");
        if (quant_so && *quant_so)
            quant = symbol<TVMFFISafeCallType>(load(quant_so), "__tvm_ffi_mxfp8_quantize");
        configs = symbol<TVMFFISafeCallType>(lib, "__tvm_ffi_trtllm_get_valid_moe_configs");
        publish = symbol<Publish>(lib, "FlashInferSetCurrentCubin");
        symbol<Register>(lib, "FlashInferSetCubinCallback")(cubin);
        moe = op;
        return nullptr;
    } catch (const std::exception& e) { last_error = e.what(); return last_error.c_str(); }
}
extern "C" const char* fi_run(FiRun* args) {
    last_error.clear();
    try {
        check(args, "fi_run needs arguments");
        launch(*args);
    } catch (const std::exception& e) {
        if (last_error.empty()) last_error = e.what();
    }
    return last_error.empty() ? nullptr : last_error.c_str();
}
extern "C" const char* fi_configs(int tokens, int precision, int* pairs, int capacity, int* count) {
    last_error.clear();
    try {
        check(moe && configs && count && capacity >= 0 && (capacity == 0 || pairs)
              && tokens > 0 && (tokens<=8192 || (tokens==16384 && precision==2))
              && precision >= 0 && precision <= 2, "bad config query");
        constexpr int BF16 = 0x101000, MXFP8 = 0x110080d, MXFP4 = 0x110040c;
        auto values = ffi::Function::InvokeExternC(nullptr, configs, precision ? MXFP8 : BF16,
                          MXFP4, 0, 16, 3584, 3584, 768, 448, 10, true, 0, false, tokens, false)
                          .cast<ffi::Array<ffi::Array<int64_t>>>();
        *count = int(values.size());
        for (int i = 0; i < std::min(capacity, *count); ++i) {
            auto value = values[i];
            check(value.size() == 2, "unexpected tactic shape");
            pairs[i*2] = int(value[0]);
            pairs[i*2+1] = int(value[1]);
        }
    } catch (const std::exception& e) {
        if (last_error.empty()) last_error = e.what();
    }
    return last_error.empty() ? nullptr : last_error.c_str();
}

extern "C" uint64_t fi_bridge_signature() { return fi_signature; }
