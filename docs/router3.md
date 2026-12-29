# Router3：TP8 预填门控

[Experts::forward](../src/experts.cpp) 在原 [rows4](router-rows.md) 已启用的行数上，分别测试融合 Top-16 和去掉重复分片。没有启用 rows4 的形状、短尾和投机验证仍走旧路。所有 rank 必须在同一次 forward 前设置相同的开关；档位 2 会改变收集缓冲区的大小。

| CLOUDSLLM_ROUTER3 | 2048 行 | 4096 行 | WIDE4：8192 / 16384 行 |
|---|---|---|---|
| 未设置或 0 | 4 × 512，ATen | 4 × 1024，ATen | 4 × 2048 / 4096，ATen |
| 1 | 4 × 512，融合选择 | 4 × 1024，融合选择 | 4 × 2048 / 4096，融合选择 |
| 2 | 同 1 | 8 × 512，融合选择 | 8 × 1024 / 2048，融合选择 |

宽档仅在 `CLOUDSLLM_WIDE4=1`、单请求预填且 `CLOUDSLLM_TENSOR_GATE` 已含 4096 时扩展现有分片策略。否则 8192 / 16384 行仍用完整 FP32 门控。宽档的 `CLOUDSLLM_ROUTER3_AUDIT` 逐层对照后者，要求全局 ID 顺序和权重位模式一致。单层验证与 [FI 大块测试](flashinfer.md#wide4-单请求长预填)共用真实权重。

```text
BF16 [T,7168] 取本卡连续行 → FP32 × FP32 门控投影，不启用 TF32
    → FP32 logits [M,896]
    → sigmoid → 按加偏置的分数选 16 个全局专家
                └─ 对选中的原始概率归一化（不加偏置）
    → ID、FP32 权重拼为 [M,32] → TP8 AllGather → 取前 T 行
    → EP2 × TP4 执行既有专家路径
```

4 分片的 M 为 T/4，rank 4–7 重复 0–3 的计算，汇集后丢弃副本。4096 行启用档位 2 后，每卡只算一次独立的 512 行，按 rank 排列恰好覆盖输入。每卡 FP32 投影从 13.153 GFLOP 降到 6.577 GFLOP，汇集输出从 1 MiB 降到 512 KiB。投影修改了行数，不能凭计算精度相同判断输出相同。

[选择核](../src/router3.cu) 为每行缓存 896 个 sigmoid 概率。将专家做两种互斥分组，取各组最大值中的第 16 名作为阈值下界，仅丢弃小于较高下界的项。超过 32 个候选时回退到完整分段归并，保留并列项；并列顺序按当前 ATen 版本的排序网络复原。换版本需重测。有限输入和非零归一化分母是检查前提。编译时不启用 `--use_fast_math`。

## 逐项复验

八卡同机，`MODEL` 指向完整快照，`CLOUDSLLM_FI_LIB` 为含本次扩展的目录。加载门控权重即可：

```bash
PYTHONPATH="$CLOUDSLLM_FI_LIB:." torchrun --standalone --nproc-per-node=8 \
    tests/router3_check.py "$MODEL" --bench
```

[检查脚本](../tests/router3_check.py) 先测并列与超限回退，再用第 1、45、92 层真实门控和两个种子的合成激活。各档逐位对齐旧 rows4 的 FP32 logits、按序全局 ID、归一化权重。通过时打印 `ROUTER3 fixtures=12 exact=1`。`--bench` 计入 FP32 输入转换、投影、选择、打包、AllGather 和拆包，不含专家计算。各档按交错顺序录 12 轮，每轮 8 次热图重放，取最慢 rank 的每次平均时长，再算中位数，单位 μs/层。

## 真实隐藏态与耗时分开验证

启动前设置 `CLOUDSLLM_TENSOR_GATE=rows4:2048,4096`。以下两项可在同一次载入后，在各 rank 同步切换：

- 诊断时设置 `CLOUDSLLM_ROUTER3=1` 或 `2`、`CLOUDSLLM_ROUTER3_AUDIT=1`。对同一真实激活额外执行完整的 rows4 门控和通信，在 FI 分派前逐层检查全局 ID 次序、权重位模式及有限性。所有 rank 一起报告失败，rank 0 每累计 92 层打印 `ROUTER3 audit ... exact=1`。该诊断含主机同步，不能用于计时或图捕获。
- 计时时关闭 `CLOUDSLLM_ROUTER3_AUDIT`。核对 `ROUTER3 hit` 的档位、总行数和本地行数，固定同一份前缀快照与输入，交替切换 0、1、2，比较每次完整 FFN 与网络时间。首层是稠密层，只有余下 92 层经过该门控。
