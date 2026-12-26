// CPU-only ABI test double: no kernels or synthetic timings.
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <cassert>
#include <string>

using namespace tvm::ffi;
using Loader = void (*)(const char*, const char*);
static Loader fetch;
static std::string blob;
extern "C" void FlashInferSetCubinCallback(Loader loader) { fetch = loader; }
extern "C" void FlashInferSetCurrentCubin(const char* data, int n) { blob.assign(data, n); }

static void check_quant(TensorView x, TensorView y, TensorView s, int64_t layout, int64_t k, bool pdl) {
    assert(x.dtype().bits == 16 && y.dtype().bits == 8);
    assert(s.numel() == y.numel() / 32 && s.ndim() == 1 && layout == 2 && k == 3584 && !pdl);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(mxfp8_quantize, check_quant)

extern "C" int __tvm_ffi_trtllm_get_valid_moe_configs(void*, const TVMFFIAny* in,
                                                         int32_t size, TVMFFIAny* out) {
    TVM_FFI_SAFE_CALL_BEGIN();
    PackedArgs a(reinterpret_cast<const AnyView*>(in), size);
    assert(size == 14 && a[1].cast<int>() == 0x110040c && a[6].cast<int>() == 768);
    *reinterpret_cast<Any*>(out) = Array<Array<int64_t>>{{16, 22}, {32, 11}};
    TVM_FFI_SAFE_CALL_END();
}
extern "C" int __tvm_ffi_trtllm_fp4_block_scale_moe(void*, const TVMFFIAny* in,
                                                        int32_t size, TVMFFIAny* out) {
    TVM_FFI_SAFE_CALL_BEGIN();
    PackedArgs a(reinterpret_cast<const AnyView*>(in), size);
    assert(size == 43 && a[21].cast<int64_t>() == 896 && a[22].cast<int64_t>() == 16);
    assert(a[26].cast<int>() == 768 && a[28].cast<int>() == 448 && a[30].cast<int>() == 5);
    assert(a[33].cast<int>() == 10 && a[35].cast<Array<int64_t>>().size() == 2);
    assert(a[36].cast<bool>() && !a[40].cast<bool>() && a[38].cast<Array<Tensor>>().empty());
    assert(a[7].cast<TensorView>().size(1) == 1536 && a[14].cast<TensorView>().size(2) == 384);
    assert(a[8].cast<TensorView>().size(2) == 112 && a[15].cast<TensorView>().size(2) == 24);
    auto x = a[5].cast<TensorView>();
    auto scale = a[6].cast<Optional<TensorView>>();
    assert((x.dtype().bits == 8) == scale.has_value());
    assert(TVMFFIEnvGetStream(kDLCUDA, x.device().device_id) == reinterpret_cast<void*>(42));
    fetch("payload", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    if (blob != "abc") throw std::runtime_error("cubin load failed");
    auto p = Tensor::FromEnvAlloc(TVMFFIEnvTensorAlloc, {32, 3584}, {kDLBfloat,16,1}, x.device());
    auto perm = Tensor::FromEnvAlloc(TVMFFIEnvTensorAlloc, {x.size(0)*16}, {kDLInt,32,1}, x.device());
    Array<Tensor> outputs;
    if (!a[31].cast<bool>()) outputs = Array<Tensor>{p, Tensor{}, perm};
    *reinterpret_cast<Any*>(out) = outputs;
    TVM_FFI_SAFE_CALL_END();
}
