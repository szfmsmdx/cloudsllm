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
$(OUT)/%.o: src/%.cu
	@mkdir -p $(OUT)
	$(NVCC) $(COMMON) -arch=$(ARCH) -Xcompiler=-fPIC --expt-relaxed-constexpr -lineinfo -MMD -c $< -o $@
-include $(OBJECTS:.o=.d)
ifeq ($(FLASHINFER),1)
include tools/flashinfer.mk
endif
