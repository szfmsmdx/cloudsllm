# MXFP4 路由专家微基准

在一个 B300 上测量 Kimi K3.1 Pro 单层的路由专家计算。输入是路由分支降维得到的 3584 维向量、每个 token 选出的 16 个专家编号及其组合权重。输出是 3584 维 FP32 向量，供后续归并、[归一化和升维](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_10x__default/modeling.py#L11-L14)使用。测量不含路由器、共享专家、分发通信、升降维、模型加载和投机接受。

## 编译与运行

在项目根目录用 CUDA 13.0 编译。每次运行生成 896 个专家的合成权重，权重和尺度占约 15.72 GB。建议单卡至少有 18 GB 可用显存。

```sh
mkdir -p build
nvcc -O3 -std=c++20 -arch=sm_103 -Iinclude src/moe.cu tools/moe_bench.cu -o build/moe_bench
build/moe_bench 1 1 11
build/moe_bench 1 5 11
build/moe_bench 16 5 11
build/moe_bench 48 5 11
```

三个参数依次为批量 1–48、每请求 token 数 1 或 5、计时次数。宽度 5 覆盖 DFlash2 验证时的张量规模。微基准使用固定种子，每个 token 无放回均匀抽取 16 个专家，结果写回原槽位。真实路由的偏斜与时间局部性需另行测量。

## 数据布局与计算

[设备接口](../include/cloudsllm/moe.cuh)按专家顺序连续存放 W1、W2、W3，各矩阵行优先排列。W1 与 W3 为 3072 × 3584，W2 为 3584 × 3072。每个字节的低四位排在前面，每 32 个 E2M1 数共享一个有限的 E8M0 尺度。调用方负责校验专家编号和尺度，准备互不重叠的缓冲区。

[CUDA 算子](../src/moe.cu)有三条路径。

- 标量对照 `run_scalar` 逐元素查表解码 E2M1。
- 向量版 `run` 在同一 warp 内计算 W1 和 W3 两行，复用输入。每线程读取八个 BF16 激活和两组各四字节的权重，借助 [CUDA FP4 转换](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-math-api/cuda_math_api/group__CUDA__MATH__FP4__MISC.html)解包。
- 分组版 `run_grouped` 在 GPU 上按专家分桶，每组最多处理同一专家的 8 条路由。warp 内将 E2M1 和尺度转换为 BF16，使用 `mma.sync.m16n8k16` 指令计算 16 个输出通道。调用方在设备上预留一份 `RoutingPlan`，每次调用自动重置计数器。同一 token 的本地专家编号不得重复。

按[模型配置](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/config.json)与 [SiTU 定义](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/activation/situ_and_mul.py)，令 g = W1 x，u = W3 x，计算

```text
h = BF16(4 tanh(g/4) sigmoid(g) × 25 tanh(u/25))
y = sum_i routing[i] × W2[i] h[i]
```

三个矩阵乘及 16 路归并均使用 FP32 累加。

## EP2 × TP4 分片验证

`run_tp4` 与 `run_grouped_tp4` 分别使用向量版和分组版。每个 rank 拥有 448 名专家，每名专家保存 W1、W3 的 768 行及 W2 对应的 768 列。输入与输出仍为 3584 维，激活暂存区改为每条路由 768 维。路由编号为本地的 0–447 或远端的 −1。权重在全部 16 个专家上归一化，远端槽位跳过，输出留给调用方执行 all-reduce。分组版无需提供 `order`。

分片专用的 `run_wide_tp4` 将每一轮路由的上限从 240 提高到 2048，按专家分配 8、16 或 32 列的矩阵乘任务。它使用单独的 `WideRoutingPlan`。

[分片测试](../tests/moe_tp4.py)需要 PyTorch、模型目录下的 `model-00002-of-000096.safetensors` 和 CUDA 编译工具。它读取零基第 1 层的路由器、降维及选中的专家权重，输入合成 BF16 隐藏态，独立解包为 FP32 并对照 PyTorch 矩阵乘。相对 L2 必须低于 0.001，两种分组路径的输出必须逐元素一致。测试还会将所有路由设为远端，检查本地输出清零。每条路径报告 20 次 CUDA Event 计时的平均毫秒数。

```sh
nvcc -O3 -std=c++20 -arch=sm_103 -Iinclude --shared -Xcompiler -fPIC src/moe.cu tests/moe_tp4.cu -o build/libmoe_test.so
python3 -B tests/moe_tp4.py .local/model build/libmoe_test.so --tokens 5 --rank 7
python3 -B tests/moe_tp4.py .local/model build/libmoe_test.so --tokens 240 --rank 0
python3 -B tests/moe_tp4.py .local/model build/libmoe_test.so --tokens 2048 --rank 0
```

## 如何读结果

- [微基准](../tools/moe_bench.cu)先用 CPU 双精度点积抽查首、中、尾三条路由的 W1/W3 激活及 W2 输出，校验全部 16 路归并结果，再逐元素比较两种优化实现与标量基线的最终输出。相对 L2 超过 0.0003、最大绝对误差超过 0.01、非有限值或阶段校验失败时返回非零，不输出性能结论。
- 三条路径各预热一轮后交替计时。CUDA Event 覆盖 W1/W3、SiTU、W2 和加权归并，报告每条路径的中位毫秒数及标量与分组版时间之比。标量版和向量版复用在主机上预先排序的路由，分组版计入 GPU 分桶成本。权重生成、主机排序、传输与校验均不计入。
- `unique_TBps` 按不同专家数 × 3 × 3072 × 3584 × (1/2 + 1/32) 字节除以耗时计算。该指标按每个专家仅读一次计量。缓存命中、重读及激活访存另需通过硬件计数器观察。
- 两种验证都使用合成输入。跨卡并行、整层精度和端到端 AgentX 吞吐均需单独验证。
