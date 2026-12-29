# 可选的归一化、TopK 与采样路径

在仓库根目录构建。两项编译选项可单独开启，默认都关闭。带选项的产物和原构建分开。

```sh
make -j8 -f tools/gpu.mk QA_RMS=1 SHORTLIST_TOPK=1
export PYTHONPATH="$PWD/build/gpu/qa-rms/shortlist:$PYTHONPATH"
export CLOUDSLLM_RADIX_TOPK=1
export CLOUDSLLM_STABLE_CDF=1
```

若同时启用 `FLASHINFER=1`，扩展目录再加一层 `/flashinfer`。启动新进程前选择对应目录。要恢复默认行为，使用未带这两项选项的构建和原来的运行环境。

| 选项 | 生效条件 | 变化 |
| --- | --- | --- |
| `QA_RMS=1` | 连续、对齐的 BF16 输入，2048 或 4096 行，宽 1536 | Q-A 投影的 RMSNorm 按行数选择线程分组。其他形状沿用通用核。 |
| `SHORTLIST_TOPK=1` | 分页路径启用 `CLOUDSLLM_RADIX_TOPK=1`，单请求续 2048 或 4096，每分片跨度至少 40960，工作区足够 | 抽样估算阈值。逐行检查候选数；少于 2048 或超过 6144 时改做全量选择，保留原来的并列顺序与 int64 输出。 |
| `CLOUDSLLM_STABLE_CDF=1` | 运行时开启，单行 CUDA FP32 词表累加 | 复制成两行做前缀和，只使用第一行，避免单行扫描的舍入波动。不增加随机数或草稿位置。设为 0 恢复单行扫描。 |

单卡 B300 的局部对照：4096 × 1536 归一化从 14.62 降到 5.53 μs；320K 前缀续 4096，分片选择从 1437.12 降到 204.21 μs。后者只计选择，不含打分和跨卡传输。两项分别覆盖 9 类回退和 12 个选择用例。CDF 检查固定随机数，比较三轮各 128 次的采样结果。
