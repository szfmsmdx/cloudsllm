# Run from the repository root: make -f tools/gpu.mk -j8
PYTHON ?= python3
CUDA_HOME ?= /usr/local/cuda
NVCC := $(CUDA_HOME)/bin/nvcc
SITE := $(shell $(PYTHON) -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
PYINC := $(shell $(PYTHON) -c 'import sysconfig; print(sysconfig.get_path("include"))')
TORCH ?= $(SITE)/torch
NCCL ?= $(SITE)/nvidia/nccl
ARCH ?= sm_103a
OUT ?= build/gpu
# Keep the experimental BF16 Q-A normalization in a separate build tree.
ifeq ($(QA_RMS),1)
override OUT := $(OUT)/qa-rms
endif
ifeq ($(SHORTLIST_TOPK),1)
override OUT := $(OUT)/shortlist
endif
ifeq ($(FLASHINFER),1)
override OUT := $(OUT)/flashinfer
endif
COMMON := -Iinclude -std=c++20 -O3
HOST := $(COMMON) -fPIC -fopenmp -fvisibility=hidden -I$(PYINC) -I$(TORCH)/include \
        -I$(TORCH)/include/torch/csrc/api/include -I$(CUDA_HOME)/include -I$(NCCL)/include
LINK := -L$(TORCH)/lib -L$(NCCL)/lib -L$(CUDA_HOME)/lib64 -Wl,-rpath,$(TORCH)/lib:$(NCCL)/lib:$(CUDA_HOME)/lib64 \
        -ltorch_python -ltorch -ltorch_cuda -ltorch_cpu -lc10_cuda -lc10 -lcudart -l:libnccl.so.2
OBJECTS := $(addprefix $(OUT)/,weights.o draft.o checkpoint.o distributed_draft.o verify.o experts.o reduce.o reduce_aten.o kda.o kda_prefill.o moe.o ops.o dcp.o compact_attention.o stage.o select.o nucleus.o nucleus_aten.o paged.o network.o scheduler.o timing.o server.o bindings.o)
OBJECTS += $(addprefix $(OUT)/,kda3.o index3.o mix3.o post7.o tail3.o router3.o reduce4.o decode7.o mla4_pack.o)
LINK += -lcublasLt -L$(CUDA_HOME)/lib64/stubs -lcuda -ldl
$(OUT)/_cloudsllm.so: $(OBJECTS)
	$(CXX) -shared -fopenmp $^ $(LINK) -o $@
ifeq ($(QA_RMS),1)
$(OUT)/ops.o: COMMON += -DCLOUDSLLM_QA_RMS
endif
ifeq ($(SHORTLIST_TOPK),1)
$(OUT)/select.o: COMMON += -DCLOUDSLLM_SHORTLIST_TOPK
endif
$(OUT)/%.o: src/%.cpp
	@mkdir -p $(OUT)
	$(CXX) $(HOST) -MMD -MP -c $< -o $@
CUDA_TARGET = -arch=$(ARCH)
$(OUT)/mix3.o $(OUT)/post7.o $(OUT)/index3.o $(OUT)/tail3.o $(OUT)/reduce4.o $(OUT)/decode7.o: CUDA_TARGET = -gencode arch=compute_103a,code=sm_103a
$(OUT)/%.o: src/%.cu
	@mkdir -p $(OUT)
	$(NVCC) $(COMMON) $(CUDA_TARGET) -Xcompiler=-fPIC --expt-relaxed-constexpr -lineinfo -MMD -c $< -o $@
-include $(OBJECTS:.o=.d)
# Optional score-only DSO. Keep the base extension independent of DeepGEMM;
# the engine opens this sibling only when explicitly requested at runtime.
ifeq ($(SCORE5),1)
DG_INCLUDE ?= $(SITE)/deep_gemm/include
$(OUT)/_cloudsllm.so: | $(OUT)/score5.so
$(OUT)/score5.so: src/index5.cu src/index3.cuh include/cloudsllm/dcp.cuh
	@mkdir -p $(OUT)
	$(NVCC) $(COMMON) -I$(DG_INCLUDE) -gencode arch=compute_103a,code=sm_103a \
		-Xcompiler=-fPIC -shared --expt-relaxed-constexpr -lineinfo -Xptxas=-v \
		-MMD -MF $(OUT)/index5.d -MT $@ $< -L$(CUDA_HOME)/lib64/stubs -lcuda -o $@
-include $(OUT)/index5.d
endif
ifeq ($(FLASHINFER),1)
include tools/flashinfer.mk
# Independent callback and publisher for the sparse MLA cubins.
MLA4_PROVIDER ?= $(SITE)/flashinfer_jit_cache/providers/sm103a/jit_cache/fmha_gen/fmha_gen.so
$(OUT)/_cloudsllm.so: | $(OUT)/mla4.so
$(OUT)/mla4.so: src/mla4.cpp src/mla4.h $(FI_SRC)/bridge.cpp $(FI_SRC)/bridge.h
	@mkdir -p $(OUT)
	$(CXX) $(FI_DSO) -fvisibility=hidden -DMLA4_PROVIDER='"$(MLA4_PROVIDER)"' $< $(FI_TVM) $(FI_SSL) $(FI_CRYPTO) -ldl -o $@
endif
