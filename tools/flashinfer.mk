# Included by tools/gpu.mk only with FLASHINFER=1. Use a separate OUT for
# every object, including code which owns an Experts value or its destructor.
FI_SRC := src/flashinfer
FI_TEST := tests/flashinfer
TVM_FFI_DIR ?= $(SITE)/tvm_ffi
FI_TVM := -I$(TVM_FFI_DIR)/include -L$(TVM_FFI_DIR)/lib -Wl,-rpath,$(abspath $(TVM_FFI_DIR))/lib -ltvm_ffi
FI_SSL := $(if $(OPENSSL_DIR),-I$(OPENSSL_DIR)/include -L$(OPENSSL_DIR)/lib)
FI_CRYPTO := $(shell $(CXX) $(FI_SSL) -E -x c++ -include openssl/sha.h /dev/null >/dev/null 2>&1 && echo -lcrypto)
FI_DSO := -std=c++17 -O3 -fPIC -shared
COMMON += -DCLOUDSLLM_USE_FLASHINFER
HOST += -DCLOUDSLLM_USE_FLASHINFER -I$(FI_SRC)
LINK += -ldl

# Keep TVM and the optional provider out of the extension's link dependencies.
# The two adapters load dynamically on explicit runtime selection.
$(OUT)/_cloudsllm.so: $(OUT)/fi_native.o $(OUT)/front6.o | $(OUT)/bridge.so $(OUT)/adapt.so
$(OUT)/front6.o: CUDA_TARGET = -gencode arch=compute_103a,code=sm_103a
$(OUT)/fi_native.o: $(FI_SRC)/fi_native.cpp
	@mkdir -p $(OUT)
	$(CXX) $(HOST) -MMD -MP -c $< -o $@
-include $(OUT)/fi_native.d $(OUT)/front6.d

$(OUT)/bridge.so: $(FI_SRC)/bridge.cpp $(FI_SRC)/bridge.h
	@mkdir -p $(OUT)
	$(CXX) $(FI_DSO) $< $(FI_TVM) $(FI_SSL) $(FI_CRYPTO) -ldl -o $@
$(OUT)/adapt.so: $(FI_SRC)/adapt.cu $(FI_SRC)/adapt.h $(FI_SRC)/bridge.h
	@mkdir -p $(OUT)
	$(NVCC) -std=c++17 -O3 -shared -Xcompiler=-fPIC -arch=$(ARCH) $< -o $@
$(OUT)/mock.so: $(FI_TEST)/mock.cpp
	@mkdir -p $(OUT)
	$(CXX) $(FI_DSO) $< $(FI_TVM) -o $@
$(OUT)/settings-check: $(FI_TEST)/settings_check.cpp $(FI_SRC)/fi_settings.hpp
	@mkdir -p $(OUT)
	$(CXX) -I$(FI_SRC) -std=c++17 -O2 $< -o $@

.PHONY: flashinfer-cpu-test flashinfer-adapters
flashinfer-adapters: $(OUT)/bridge.so $(OUT)/adapt.so
flashinfer-cpu-test: $(OUT)/bridge.so $(OUT)/mock.so $(OUT)/settings-check
	$(PYTHON) -B $(FI_TEST)/check_package.py
	$(PYTHON) -B $(FI_TEST)/smoke.py $(OUT)
	$(OUT)/settings-check "$$(mktemp $(OUT)/profile.XXXXXX)"
	$(PYTHON) -B $(FI_TEST)/check_layout.py
