# B300：高并发验证和长短请求调度

目标模型每轮验证 1 个锚点和 4 个草稿 token。B 是同一批进入验证的请求数，M = 5B 是投影行数。客户端并发、已接纳请求数和 B 不是同一指标。

沿用 [006 的八卡构建、FI 分块表与服务选项](fast-prefill.md)，包括 `CLOUDSLLM_MIX3=2`、`CLOUDSLLM_MX3=1` 和 `CLOUDSLLM_OVERLAP5=sustained`。在所有 rank 上使用同一组变量，切换配置后重启服务。以下是实验开关，默认都关闭。

## 单独测验证路径

```sh
# 固定预填和调度作对照。单请求宽块的 KV6 不改变短验证。
export CLOUDSLLM_KV6=1 CLOUDSLLM_LAST6=1

# 按组打开，分别测整步 Verify
export CLOUDSLLM_ROUTER7=1 CLOUDSLLM_MX7=1
export CLOUDSLLM_ENTRY7=1 CLOUDSLLM_POST7=1
export CLOUDSLLM_GATE7=1
```

| 开关（省略 CLOUDSLLM_） | 生效范围与变化 |
| --- | --- |
| ROUTER7 | B=1…48，未拆行的 5 位置验证。沿用 FP32 投影，改变后面的 16 专家选择和权重归一化。 |
| ROUTER_TC7 | 仅在 ROUTER7 生效时，投影沿用宽块 GATE4 的 BF16 原始输入和权重、FP32 输出。改变累加次序；ROUTER7_AUDIT 分别核对选择实现是否精确，以及相对原 FP32 投影的专家集合、权重偏差。 |
| MX7 | 扩展 MX3 到 M=150,155,…,215。按实际行数选择，也可能命中相同行数的非验证输入。保留地址与步长检查。 |
| ENTRY7 / POST7 | B=30…48 的分页验证，分别处理注意力输入、输出后的 AttnRes。保留原来的 BF16 舍入和 FP32 归约，已有融合路径优先。 |
| DECODE7 | B=37…48，注意力投影直写对称区，协作核做 TP8 拉取规约。快照边界另存结果。 |
| GATE7 | B=37…48，替代 DECODE7。两次单 CTA 同步夹一个规约核；两个投影槽交替使用，非边界层在规约后加前缀。每 12 层保存一次仍会读取的前缀。 |
| HIGH_GRAPH7 | 只让 B≥30 的验证占用 `--graphs N` 的名额。精确匹配 B，相同跨度桶访问第 8 次才录制。每张图独占临时内存池。`--graphs 0` 下无效。 |

B=30…36 仍走原规约。该区间的多播规约在半 ULP 处可与 NCCL 相差一个 BF16 格；真实验证曾出现后续草稿与接受决策改变。仅原语诊断仍覆盖这些行数。

两种直写路径都需要单机 TP8、B300 和 NVLS。单独请求直写而任一卡不具备能力时，全组退回原规约。其他必须使用 NVLS 的算子仍保留自己的启动检查。按 rank 串行执行；不要在切换批量或重放图时清零跨卡计数。关闭 GATE7 和 DECODE7 可回到原投影路径。

## 同一批里只有少数超长请求

`CLOUDSLLM_TILED_INDEX=1`、`CLOUDSLLM_PUSH_SCORES=1`、`CLOUDSLLM_RADIX_TOPK=1` 同时生效，分数能放入接收区且 B≥8、验证宽度为 5、跨度大于 2048 时，可以单独比较：

- `CLOUDSLLM_TRIM7=1`：跳过整个打分瓦片都不会被读取的尾区。保留最少 2048 个候选位置及页边界的掩码。
- `CLOUDSLLM_STRIPE7=1`：按查询行号模 8 分配接收卡，使同一请求的 5 个查询落在 5 张卡上。每个查询仍由一张卡完整选择，输出交换后恢复行序。键按原方式分片。单请求宽块无变化。

两者都应和原路径对照。单卡候选数变少，不保证抵消八卡交换和输出重排的成本。用 `CLOUDSLLM_MOE_TRACE7=1` 配合详细计时查看 8K / 16K 预填的专家分块；不要在服务测时打开。

## 调度开关

使用 `--prefill-chunk 16384 --decode-interval 4`。接纳上限 `--prefill-batch` 决定一次能从队列拿多少请求，不要求等到凑满，也不放宽每次预填的 token 预算。

- `CLOUDSLLM_TAIL7=1` 配合 LAST6。短提示的剩余输出不超过 5 个 token，且队列为空、没有借过验证机会时，在共享 16K 正文前尝试多验证一次。没有强制接受；仅在下一次有合适的短尾时抵扣。
- `CLOUDSLLM_PAIR7=1` 在 B≥30、只有一条已开始的正文、无新排队的窗口，把两次“4 轮验证 + 4K”改成一次“8 轮验证 + 8K”。先实际提交一次 4K，每轮再检查。可见停顿可能变长。
- `CLOUDSLLM_WIDE_GAP7=1` 只在 sustained、B≥12、全部走验证、只有一条正文且没有其他排队时，把正文放宽到 16K 或 8K。首次提交前只扣除正文自身的排队计数。按上面的上限 48 和间隔 4，B=12…23 每两轮、B≥24 每四轮提交一次，不借额外验证。与 PAIR7 同开时关闭 PAIR7。大块期间不能抢占。
- `CLOUDSLLM_BURST7=1` 在首批至少 16 条全新短尾提交之前，若连同已排队的请求能达到 32 条，就在原准入预算内按 FIFO 补充短请求。遇长请求、取消或资源不足即停止，不等新请求。前后两组各至少 16 条、余组同长且能一次处理完时，允许两次预填连续提交一次。

用 `CLOUDSLLM_PLAN7_LOG=1` 检查实际命中：看 decode 的 `pulled`、prefill 的 `paired`、`wide_gap7`、`topup7` 和 `burst7`，以及 credit 的 `used`。先核对实际完成数、有效输出、缓存和接受分布，再看排队、短首帧、TPOT、长首帧和全组时间。

## 验证

提交前运行 `make test`。在仓库根目录使用同一份已构建的 FlashInfer 对象目录。路由边界检查只需要一张卡；后面三组分别独占八卡。

```sh
python3 -B tests/router7_check.py "$CLOUDSLLM_FI_LIB/_cloudsllm.so"
torchrun --standalone --nproc-per-node=8 tests/post7_check.py "$CLOUDSLLM_FI_LIB"
torchrun --standalone --nproc-per-node=8 tests/stripe7_check.py "$CLOUDSLLM_FI_LIB" --bench
torchrun --standalone --nproc-per-node=8 tests/decode7_check.py "$CLOUDSLLM_FI_LIB"
```

前两组检查路由与残差。第三组每卡独立模拟八个接收方，不包含跨卡带宽；最后一组做真实八卡规约，并交错切换缓冲和信号。整网还需对照当前及下一步 logits、接受数、纠正 token 与真实输出。审计仅用于单独的 eager 任务：`CLOUDSLLM_ROUTER7_AUDIT=1`、`CLOUDSLLM_MX3_SHADOW=1`、`CLOUDSLLM_DECODE7_AUDIT=1`。测时关闭审计。
