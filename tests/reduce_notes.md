# 单机八卡 IPC 归约验证

实现位于 [reduce.cu](../src/reduce.cu) 和 [reduce_aten.cpp](../src/reduce_aten.cpp)。保留 NCCL 作为默认路径。只有八个进程使用相同的 GPU 编号顺序、相同的通信顺序和各自独占的 GPU 时才启用。每个进程只使用一条执行流，所有分组及 CUDA Graph 共用的工作区均串行访问。

## 接入

1. 通信组完成 NCCL 初始化后，在第一次录图之前，各 rank 一起调用 `PeerReduce::create(group, capacity_bytes)`。用 NCCL 交换 IPC 句柄和映射结果。任意 rank 不可用、配置不一致、容量为 0 都会全组回退。八卡同时运行 240 个位置时，注意力 BF16 为 3,440,640 字节，MoE FP32 合并缓冲为 10,321,920 字节。96 MiB 可容纳 2048 个位置的两种输入。
2. 保持原有张量校验。仅当对象存在且 `peer->run(x)` 返回 true 时跳过原 NCCL 调用。输入必须连续，支持偏移视图。非 BF16/FP32、零长度、超容量或长度不足整 16 字节向量的输入保留给 NCCL。每个 rank 必须以相同次序提供相同形状和 dtype。启动后的 CUDA 错误视为整组故障，不能对部分结果重试。
3. 最后一次图回放结束后，在销毁 NCCL 通信组之前，各 rank 一起调用 `peer->close(group)`。先同步设备并关闭每个导入映射，再一起确认并释放导出内存。异常路径的析构函数不尝试集体通信，交给 CUDA 上下文退出时清理。

## 数据顺序

每个 CTA 独占一组 256 向量块。工作区中有按 CTA、来源 rank 与阶段隔离的 ready/done 标记。每个 CTA 在 GPU 上更新自己的 64 位代际，因此不同 grid 大小、反复回放与普通调用可以交替使用。仅使用 cooperative launch，每张卡上限 128 个 CTA，并检查 SM 数量与启动能力。两个阶段均以 CTA 屏障、系统作用域 release/acquire 和虚拟别名屏障传递数据可见性。任一阶段等待超过 60 秒会触发设备错误。

不超过 256 KiB 时每卡读全部八份原始向量。更大输入按每 256 个向量划分 8 个连续条带，只有条带所属 rank 读取并回写该段。按固定 rank 顺序用 FP32 树形求和，BF16 仅在最终写回时转换。不同归约顺序会改变浮点末位，正确性校验使用同样的 FP32 加法顺序。

参见 [NVIDIA CUDA IPC 生命周期](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__DEVICE.html)、[cooperative kernel 启动限制](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EXECUTION.html) 和 [PTX 一致性模型](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#memory-consistency-model)。

## 测试与计时

```sh
python3 tests/reduce_check.py
make -j3 -f tests/reduce.mk
PYTHONPATH=build/gpu timeout -k 10s 120s torchrun --standalone --nproc-per-node=8 \
  tests/reduce_check.py --gpu --bench
```

第一条仅检查 CPU 分片覆盖和握手模型。后两条用于独立测试扩展，不需加载模型。八卡用例覆盖容量协商、未对齐视图、混合精度输入、交替图回放、重复归约与完整 2048 位置。计时覆盖 5、48、240、2048 个位置。每个 rank 测量 7 组，每组 20 次，报告各 rank 每次平均耗时的组间中位数，再取最慢 rank。对比同形状、同精度、同录图方式下的 NCCL。只按实测有收益的形状启用，并在完整模型上复核数值差异。
