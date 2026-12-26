# DSA 紧凑注意力微基准

[两个实验入口](../include/cloudsllm/compact_attention.cuh)只覆盖 [Retriever](../src/paged.cpp) 收集所选键之后、输出投影之前的计算。执行器默认路径不变。当前已经在 CUDA 13、`sm_103a` 编译通过，仍需 GPU 正确性和耗时对照。

## 输入与精度

单个 rank 处理 N 行查询，每行含 96 个头，选择 C 个键。N 取 1 至 256，C 取 1 至 2048，包含不足整组的情况。输入和输出都是同一设备上的连续张量。查询、键值和输出首地址按 16 字节对齐。

| 参数 | 类型 | 形状 | 用途 |
| --- | --- | --- | --- |
| absorbed | BF16 | N × 96 × 576 | 已合并键投影的查询 |
| selected | BF16 | N × C × 576 | 所选紧凑键，前 512 列同时用作值 |
| invalid | bool | N × C | 真值屏蔽该位置的所有头 |
| context | BF16 | N × 96 × 512 | 送入值投影的输出 |

[完整融合路径](../src/compact_attention.cu) `compact_attention` 中一个线程块计算一行的 16 个头。先用 BF16 Tensor Core 和 FP32 累加计算 QK，按现有 BMM 路径舍入到 BF16，再用 FP32 乘以 1/√192、屏蔽和归一化。全屏蔽行的输出为零。归一化后的概率再次舍入 BF16，PV 用 FP32 累加并输出 BF16。

2048 个键的一行占 2.36 MB，完整归一化分母须等所有键打分后才能确定。为保留概率的舍入位置，第二遍只重读值的 512 列。线程块内保留打分，重算指数，按 256 个键一组在共享内存交换概率。各 warp 分担 64 列输出，用 `movmatrix` 转置 BF16 对。点积的分组次序和 softmax 归约次序可能造成与 PyTorch 的末位差异。

另一条路径 `compact_softmax` 在两次 BMM 之间原地处理 BF16 打分张量 `[N,96,C]`，合并缩放、掩码、FP32 softmax 与 BF16 转换。每个头由一个线程块计算。保留当前收集算子对无效键值的清零规则，避免后续 BMM 读取未定义值。

## 代价估算

预填充 2048 个位置时，每个 rank 处理 N=256 行。取 C=2048，两次矩阵乘法合计约 109.52 GFLOP。表中按张量大小估算逻辑读写量，忽略掩码、库工作区和片上缓存，无法由此直接推算实测 HBM 流量。

| 单 rank、单层计算 | 逻辑读写量 | 来源 |
| --- | ---: | --- |
| 输入读取一次并写出结果 | 0.657 GB | 查询、所选键值和结果 |
| PyTorch 原路径 | 3.661 GB | QK、PV 分别读取键和值，每个打分或概率元素合计 48 字节，包含末尾结果复制 |
| 两次 BMM 加融合 softmax | 1.597 GB | 打分和概率每元素共 8 字节，PV 直接写入输出 |
| 单内核完整融合 | 6.899 GB | 6 个头组各读一次键和一次值，组间可能命中 L2 |

完整融合减少临时张量和启动次数，也增加了不同头组对键值的重复读取。短批次时同时工作的线程块较少。应按不同 N 分开决策，优先核对相同精度下的实际耗时。

## 复跑

在项目根目录运行。CPU 模式只检验布局置换和数学参考，不调用 CUDA。GPU 模式需要 PyTorch、CUDA 13、B300 和单卡可用显存，不加载模型权重。

```sh
python3 -B tests/compact_attention_check.py --cpu
mkdir -p build
nvcc -O3 -std=c++20 -arch=sm_103a -Iinclude --shared -Xcompiler -fPIC \
  src/compact_attention.cu -o build/libcompact.so
python3 -Bu tests/compact_attention_check.py --library build/libcompact.so
python3 -Bu tests/compact_attention_check.py --library build/libcompact.so \
  --graph --json build/compact-graph.json
```

[测试](../tests/compact_attention_check.py)用固定种子的合成 BF16 输入，检查 17 组边界长度、任意掩码、全屏蔽、单个有效键、等分、尖峰分布和 E4M3 解包的键值。全屏蔽必须精确为零，单个有效键的输出必须逐元素等于该值。对其余输出要求全部有限，整体相对 L2 不超过 0.005 且最大绝对误差不超过 0.0625。这些阈值只适用于此合成测试。独立 softmax 概率的相对和绝对容差为 0.008 和 1e−7。

计时使用从 E4M3 解包的 BF16 键值，所有键均有效。N=1、30、256 分别对应单行、本机 48×5 个验证位置、2048 个预填充位置在八卡上分配后的规模。默认每条路径预热三次，以轮换顺序执行 30 次，报告 CUDA Event 计时的中位微秒数，速度比为 PyTorch 中位数除以被测路径中位数。JSON 记录原始用时与误差。计时不包含索引检索、跨卡收集、值投影或通信。正式接入前还应比较真实层输入、整网 logits 和缓存恢复结果。
