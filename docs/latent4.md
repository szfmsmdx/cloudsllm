# LATENT4：八卡分摊专家输入降维

[WIDE4](flashinfer.md#wide4-单请求长预填) 的 92 个 MoE 层都要把 [T, 7168] 降到 [T, 3584]，再按每 32 个值一个 E8M0 尺度转 MXFP8。默认每卡重复做一次完整投影。打开 `CLOUDSLLM_LATENT4=1` 后，每卡只算连续 T/8 行，输入和权重仍是 BF16，投影输出仍是 FP32。

```text
K31，B=1，T=8192 或 16384
  rank r：X[r*T/8 : (r+1)*T/8] × Wᵀ → FP32 [T/8,3584]
    ├─ nvls：量化时直接多播 → 本卡复制到独立面板
    ├─ nccl：本地量化 → 两次 AllGather（数据、尺度）
    └─ fp32：AllGather 投影结果 → FI 前按原路径逐块量化
  每卡得到 T 行 MXFP8 和尺度 → 本地专家 → BF16 输出
```

`CLOUDSLLM_LATENT4_IMPL` 可显式选择上面三条路径。未指定且有 TAIL3 对称槽时选 `nvls`，没有槽时选 `nccl`。显式选 `nvls` 但没有槽会报错。两条先量化路径都使用 MX3 的 16 元素/线程方案，独立于常规量化开关。关掉 `LATENT4` 即恢复全量投影。所有 rank 的环境变量必须一致。

| T | 每卡投影行数 | 全量 FP32 面板 | MXFP8 + E8M0 面板 |
|---:|---:|---:|---:|
| 8192 | 1024 | 112 MiB | 28.875 MiB |
| 16384 | 2048 | 224 MiB | 57.75 MiB |

表内为聚合后的面板大小，不是链路实际传输量。NVLS 只借用路由输出槽的开头，后面的共享专家输出保持原位。每卡写本分片的字节偏移，跨卡屏障依次在发布前、发布后、复制后执行。FI 读独立数据和尺度，写回对称槽，不要求 FI 支持输入与输出别名。若 FI 分块，数据、尺度按每行 3584、112 字节分别偏移。

## 验证和计时

```sh
PYTHONPATH="$CLOUDSLLM_FI_LIB:." torchrun --master-addr=127.0.0.1 --nproc-per-node=8 \
    tests/flashinfer/latent4.py "$MODEL"
```

[单算子测试](../tests/flashinfer/latent4.py) 读真实第 1、45、92 层的投影权重，使用合成 BF16 隐态。切换输入后重复图回放，检查两条早量化路径与 FP32 分片汇总后量化的结果逐字节相同，并检查共享区未改写。报告与全量投影的 FP32、反量化 MXFP8 相对 L2，均须小于 0.005。成功标记 `LATENT4 transport: pass`。

`median_us` 按 full、fp32、nccl、nvls 排列。每轮连续回放 8 次 CUDA Graph，取各卡单次均值的最大值，报告 12 轮的中位数；包含降维、量化、通信和 NVLS 本地复制，不含门控、专家和尾部。

真实激活诊断另设 `CLOUDSLLM_LATENT4_AUDIT=1`，检查 `[latent4] audit`。每 92 次同形状调用汇总一次：

- `transport_diff` 比较每个目的卡上的实际数据和尺度，与各卡本地投影独立量化再汇总的结果。传输不一致或投影出现非有限值会报错。
- `fp32_diff`、`mx_diff`、`scale_diff` 分别统计分片与全量 GEMM 的 FP32 位模式、量化字节和尺度差异。每个输入行只计一次；矩阵形状改变可能改变累加顺序。

正式计时关闭 `CLOUDSLLM_LATENT4_AUDIT` 和 `CLOUDSLLM_MX3_SHADOW`，以完整 FFN 同输入结果判断收益；早量化把部分专家阶段耗时移到了投影阶段。
