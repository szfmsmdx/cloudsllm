# MXFP4 路由专家微基准

在一个 B300 上测量 Kimi K3.1 Pro 单层的路由专家计算。输入是路由分支降维得到的 3584 维向量、每个 token 选出的 16 个专家编号及其组合权重。输出是 3584 维 FP32 向量，供后续归并、[归一化和升维](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_10x__default/modeling.py#L11-L14)使用。测量不含路由器、共享专家、分发通信、升降维、模型加载和投机接受。

另有[可选 FlashInfer 后端](flashinfer.md)，支持单独构建和分片数值对比。

## 编译与运行

在项目根目录用 CUDA 13.0 编译。每次运行生成 896 个专家的合成权重，权重和尺度占约 15.72 GB。建议单卡至少有 18 GB 可用显存。

```sh
mkdir -p build
nvcc -O3 -std=c++20 -arch=sm_103a -Iinclude src/moe.cu tools/moe_bench.cu -o build/moe_bench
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

分片专用的 `run_wide_tp4` 将每一轮路由的上限从 240 提高到 2048，按专家分配 8、16 或 32 列的矩阵乘任务。它使用单独的 `WideRoutingPlan`，是 [Experts](../src/experts.cpp) 的默认路径。更长输入在路由后按 2048 个 token 分块。

另外三条实验路径共用一次性转换 `prepare_tp4`，将每 16 行 × 32 列的 E2M1 编码及尺度分别按 warp 读取顺序重排。[CPU 单测](../tests/moe_layout_test.cpp)覆盖每种字节、位置和有限尺度。转换前后字节数相同，输入和输出缓冲区必须分离，转换时间不计入单层前向。

- `run_tiled_tp4` 使用重排后的权重，保留 8、16、32 列分组。
- `run_panel_tp4` 每组处理最多 64 条路由。四个 warp 共享输入，用 `cp.async` 双缓冲预取 128 列输入。该路径需要在目标卡上验证。
- `run_prefill_tp4` 使用独立的 `PrefillRoutingPlan`，一次可分桶 4096 个 token。每组超过 32 条路由时，三个共享内存缓冲区轮换预取 64 列输入、压缩权重和尺度。W1/W3 合计使用 37,632 字节共享内存，W2 使用 31,104 字节。最后不足 33 条路由的组走 tiled 的 8、16 或 32 列分支。输入仍为 BF16，MMA 的 FP32 累加顺序不变。该路径需要在目标卡上验证。

[分片测试](../tests/moe_tp4.py)需要 PyTorch、CUDA 编译工具和相应模型分片。层号从 0 开始，路由层为 1–92，分片号为层号加一。第 1 层需要 `model-00002-of-000096.safetensors`。测试使用真实路由器、降维及专家权重，输入合成 BF16 隐藏态，独立解包为 FP32 并对照 PyTorch 矩阵乘。相对 L2 必须低于 0.001，所有分组路径的输出还需逐元素一致。三条实验路径还须与 wide 的 SiTU 中间值和 W2 分支输出逐位一致。将全部路由设为远端后检查本地输出清零。默认每条路径交错执行 20 次，用 CUDA Event 报告毫秒均值和中位数，`--quick` 只对比 wide、tiled、panel、prefill 各 5 次。

```sh
mkdir -p build
nvcc -O3 -std=c++20 -arch=sm_103a -Iinclude --shared -Xcompiler -fPIC src/moe.cu tests/moe_tp4.cu -o build/libmoe_test.so
python3 -B tests/moe_tp4.py .local/model build/libmoe_test.so --tokens 5 --rank 7
python3 -B tests/moe_tp4.py .local/model build/libmoe_test.so --tokens 240 --rank 0
python3 -B tests/moe_tp4.py .local/model build/libmoe_test.so --tokens 2048 --rank 0
for layer in 1 45 92; do
  python3 -B tests/moe_tp4.py .local/model build/libmoe_test.so --tokens 240 --rank 0 --layer "$layer" --quick
done
```

### 预填充专项对照

[独立脚本](../tools/moe_prefill.py)先用合成路由覆盖 8、16、32、64 和 2048 的分组边界及单个专家接收 4096 条路由的情况。该组只检查正确性。之后使用各层真实 gate 与合成输入。4096 个 token 的 wide、tiled、panel 依次处理两个 2048 分块，prefill 一次处理完。每条路径的计时包含 GPU 分桶、W1/W3、SiTU、W2 和归并，`wide_speedup` 为 wide 中位数除以当前路径中位数。先用下面的短测，再按需增加层数和重复次数。

```sh
python3 -uB tools/moe_prefill.py .local/model build/libmoe_test.so --layers 1 45 --repeats 8
python3 -uB tools/moe_prefill.py .local/model build/libmoe_test.so --layers 1 45 92 --rank 7 \
  --repeats 20 --json build/moe-rank7.json
```

`--rank` 选择本地权重分片，设备由 CUDA 环境决定。JSON 仅保存真实 gate 对应的单卡分片计时样本。脚本在数值错误或 CUDA 失败时退出，不写汇总结果。

## 多层负载诊断

单卡分片测试可比较同一输入下的算子差异。要观察模型前向产生的路由，用独立的八卡诊断进程设置 `CLOUDSLLM_MOE_PROFILE=1`。仅 rank 0 在全局 top-16 选出后将编号拷回 CPU，按层、分块和 EP 组输出计数。此拷贝会同步当前流，诊断时关闭 CUDA Graph。默认不开启，正式计时与验收时保持关闭。

```sh
make -f tools/gpu.mk -j8
CLOUDSLLM_MOE_PROFILE=1 PYTHONPATH=build/gpu torchrun --standalone --nproc-per-node=8 \
  tools/network_probe.py --model "$MODEL_DIR" --index "$INDEX" --input "$PROMPT_JSON" \
  --generate 2 --no-rollback 2>build/moe-routes.log
python3 -B tools/moe_profile.py build/moe-routes.log --by-layer
python3 -B tools/moe_profile.py build/moe-routes.log
```

使用本地模型、运行时索引及含 `input_ids` 的 6–2041 token JSON 输入。不同负载分开存日志，避免把相同 token 数的预填充与验证混在一起。日志仅供本地分析。

[汇总工具](../tools/moe_profile.py)检查每对 EP 计数合计为 token 数 × 16。每项指标分别取两个 EP 组的较大值，再按 token 数求样本均值。`--by-layer` 保留层号。每对记录算一个样本，`active` 是不同专家数，`peak` 是单个专家收到的最大路由数，`tilesN` 是各专家路由数除以 N 向上取整后的总和。`mean_max_weight_GB` 按每个活跃专家每个 rank 读取一次 4,386,816 字节估算，用于比较不同层的权重访问量。实际显存流量需另测。

## 如何读结果

- [微基准](../tools/moe_bench.cu)先用 CPU 双精度点积抽查首、中、尾三条路由的 W1/W3 激活及 W2 输出，校验全部 16 路归并结果，再逐元素比较两种优化实现与标量基线的最终输出。相对 L2 超过 0.0003、最大绝对误差超过 0.01、非有限值或阶段校验失败时返回非零，不输出性能结论。
- 三条路径各预热一轮后交替计时。CUDA Event 覆盖 W1/W3、SiTU、W2 和加权归并，报告每条路径的中位毫秒数及标量与分组版时间之比。标量版和向量版复用在主机上预先排序的路由，分组版计入 GPU 分桶成本。权重生成、主机排序、传输与校验均不计入。
- `unique_TBps` 按不同专家数 × 3 × 3072 × 3584 × (1/2 + 1/32) 字节除以耗时计算。该指标按每个专家仅读一次计量。缓存命中、重读及激活访存另需通过硬件计数器观察。
- 两种验证都使用合成输入。跨卡并行、整层精度和端到端 AgentX 吞吐均需单独验证。
