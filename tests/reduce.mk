# Standalone test extension, independent of the inference engine.
# make -f tests/reduce.mk && PYTHONPATH=build/gpu torchrun --standalone \
#   --nproc-per-node=8 tests/reduce_check.py --gpu --bench
.DEFAULT_GOAL := reduce-test
include tools/gpu.mk

.PHONY: reduce-test
reduce-test: $(OUT)/_reduce_test.so
$(OUT)/_reduce_test.so: $(OUT)/reduce.o $(OUT)/reduce_aten.o $(OUT)/reduce_binding.o
	$(CXX) -shared -fopenmp $^ $(LINK) -o $@
$(OUT)/reduce_binding.o: tests/reduce_binding.cpp
	@mkdir -p $(OUT)
	$(CXX) $(HOST) -MMD -MP -c $< -o $@
-include $(OUT)/reduce.d $(OUT)/reduce_aten.d $(OUT)/reduce_binding.d
