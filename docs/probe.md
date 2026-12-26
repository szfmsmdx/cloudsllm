# 八卡文本前向与验证探针

本入口在单机 8 张 B300 上运行自研模型。C++ 负责权重切分、前向、状态、采样和验证，Python 启动各 rank 并收集检查结果。编译时链接 PyTorch 的 ATen、CUDA 与 NCCL。执行路径不导入 SGLang 或 vLLM。

## 准备

在项目根目录运行。Linux x86-64，C++20，CUDA 13.0、PyTorch 2.12 cu130、NCCL 2.29、Python 3.12 和对应开发头文件。默认以 pip 安装路径查找 ATen 与 NCCL。可在 make 命令中指定 TORCH、NCCL 和 CUDA_HOME。

使用 [锁定快照](../benchmarks/agentx.json)，先核对分片内容摘要。示例中的 MODEL 与 DRAFT 分别指向主模型和草稿的本地目录，INPUT 为同一 tokenizer 生成的 JSON 文件，包含整数数组 input_ids。索引生成器只读取 safetensors 文件头。

```sh
make -f tools/gpu.mk -j8
python3 tools/weight_map.py "$MODEL" build/text.tsv
python3 tools/draft_index.py "$DRAFT" build/draft.tsv
export PYTHONPATH="build/gpu:."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
python3 -B tests/draft_native.py
torchrun --standalone --nproc-per-node=8 tools/network_probe.py \
    --model "$MODEL" --index build/text.tsv --input "$INPUT" \
    --draft "$DRAFT" --draft-index build/draft.tsv --verify-steps 16 \
    --generate 16 --timing 7 --graph
```

## 读结果

- load 统计最慢 rank 的加载时间，以及各卡的最大张量分配量。未计入驱动及其他分配器的开销。
- next 与 greedy 报告给定输入的首步候选及贪心序列。对比时保留完整输入 ID，并检查出现首个分歧处的分数差。
- rollback 对同一批次保留 1、3、5 个已验证输入，比较下一步与独立重算的 logits。浮点结果可随矩阵形状变化。另用 [KDA 测试](../tests/kda_check.py) 检查逐位状态。
- dflash2 在 rank 0 运行 5 层草稿，8 卡验证。每一步的记录依次含锚点、4 个候选、保留数及补正或额外抽样的 token。保留数包含锚点，接受的候选数等于保留数减一。
- timing 统计固定批量下单轮主模型前向和状态提交，单位毫秒。输入随机，全部写入状态以测试固定工作量。此段不运行草稿，不产生接受率数据，禁止折算为服务吞吐。

## 适用范围

首版短输入探针最多处理 2048 个位置。24 个稀疏注意力层在这个范围内按因果掩码使用所有可见位置，每个 TP rank 各存一份紧凑 FP8 缓存。可额外传入 --paged 4096，先对比短输入，再用分块输入触发跨卡检索和页管理。模型输入必须包含至少 6 个 token，且包含后续生成或候选的总长度须在容量内。所有 rank 以相同顺序调用接口，使用同一条 CUDA 流。某个 rank 异常时终止整个进程组。

完整 AgentX 需要使用[流式服务](service.md)并保留正式阶段日志。单层测量、短输入以及固定形状耗时不能作为验收结果。
