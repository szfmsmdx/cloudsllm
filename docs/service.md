# 单机八卡文本服务

执行器使用 C++20、CUDA、ATen 与 NCCL。Python 在启动时建立进程组，在网关调用固定版本的 tokenizer 并转换 HTTP 事件。模型前向、调度、请求状态、投机验证和输出计数都在 C++ 中执行。

## 启动

在 [八卡探针](probe.md) 的构建和索引步骤完成后，找一个新的私有目录存放本轮 socket 和日志。下面的两个进程组分别在两个终端运行，使用相同的 RUN 和 MODEL 路径。需要 Linux 和 8 张互相支持 CUDA IPC 的 B300。

```sh
mkdir -m 700 "$RUN"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="build/gpu:."
python3 tools/prefetch.py "$MODEL"
torchrun --standalone --nproc-per-node=8 tools/serve.py \
    --model "$MODEL" --index build/text.tsv \
    --draft "$DRAFT" --draft-index build/draft.tsv \
    --socket "$RUN/backend.sock" --chunked
```

看到 `cloudsllm listening` 后，用单独的网关虚拟环境启动第二个进程。两者只在本机通信。请勿向公网发布调试服务。

```sh
python3 -m pip install -r gateway/requirements.txt
python3 -m gateway.server --model-dir "$MODEL" --socket "$RUN/backend.sock"
```

通过回环端口 8000 发送流式请求，7500 采集指标。请求格式和原生帧定义见[传输协议](../gateway/protocol.md)。压测结束后先关网关，再向 torchrun 发送 TERM，等待所有 rank 退出并确认显存释放。下一次使用新目录。

## 长输入候选配置

先按[可选 FlashInfer 构建](flashinfer.md)设置 `CLOUDSLLM_FI_LIB` 和 `CLOUDSLLM_FI_PACKAGE`，准备权重、索引和空的私有目录。下列命令复用上面的网关。每张卡对应的 230 GiB 主机内存上限包括 1024 个冷检查点，其余空间用于页换入换出。需要额外预留系统和回放客户端使用的内存。

```sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$CLOUDSLLM_FI_LIB:$PWD"
export CLOUDSLLM_MOE_LAYOUT=flashinfer CLOUDSLLM_FI_PRECISION=k31
export CLOUDSLLM_FI_ROUTE=k31 CLOUDSLLM_FI_REDUCTION=k31
export CLOUDSLLM_TENSOR_GATE=rows4:2048,4096
export CLOUDSLLM_RADIX_TOPK=1 CLOUDSLLM_RADIX_TOPP=1
export CLOUDSLLM_TILED_INDEX=1 CLOUDSLLM_PUSH_SCORES=1 CLOUDSLLM_DSA=softmax
torchrun --standalone --nproc-per-node=8 tools/serve.py \
    --model "$MODEL" --index build/text.tsv \
    --draft "$DRAFT" --draft-index build/draft.tsv --socket "$RUN/backend.sock" \
    --active 48 --pages 159952 --states 240 --chunked --dp-draft --graphs 0 \
    --host-gib 230 --host-checkpoints 1024 --prefill-chunk 4096 \
    --prefill-batch 4 --decode-interval 4 --seed 42
```

初次联调用的底层 MoE 动态库来自固定对照镜像，与标准发行包的二进制不同。复现实验要记录实际加载的库与哈希，先运行单层和[整网诊断](diagnostics.md)。启用联合投影、FP8 检索和分片 FFN 时，使用[快速预填配置](fast-prefill.md)里的编译选项和环境变量。

**服务保持 `--graphs 0`。** 旧版 48 路、131072 个前缀 token 曾只对齐 42 行；共享内存池时也遇到过第二张图首次回放崩溃。使用稳定 CDF 和每个形状独立的内存池后，固定 48 路、32K / 128K / 320K 三档前缀，432 个验证块的候选、保留数、纠正 token 和下一步 logits 与普通执行一致。尚未覆盖动态批量和持续切换形状，且每个新形状都要支付录图时间和显存成本。

## 状态与调度

- 每个物理页对应 64 个逻辑位置，位置按序号模 8 分片。每个 rank 保存每页 8 行 FP8 紧凑 KV 以及 BF16 检索键。检索器跨卡交换分数，按全局 top-2048 选键，再通过 IPC 读取目标 KV。序列末尾不可见位置在打分和 softmax 时屏蔽。
- 只有逐 token 相等的已提交前缀才可命中。共享完整页时一同复制 KDA 状态、卷积历史和草稿环形缓存。检查点在 256 的倍数处建立，至少保留最后一个输入 token 重算。活跃请求独占状态槽。
- 第一个输出直接从主模型抽样。每轮验证一个锚点和四个真实草稿候选，提交锚点与实际接受的候选，再抽样补正或奖励 token。接近上下文尾部而不足 5 个位置时，直接调用主模型采样。输出达到客户端请求上限就结束，未发送的候选不进入用量。
- `--chunked` 开启分块 KDA 预填，状态以 FP32 保存，矩阵运算存在 BF16 舍入差异。关闭此开关可用逐步递推做对照。短验证始终保留逐步回滚路径。
- 默认关闭 MoE 路由诊断。仅在独立诊断时设置 `CLOUDSLLM_MOE_PROFILE=1`，该选项会同步设备并影响计时。

## 使用边界

当前是文本推理原型。默认将 KV 和检查点存于 GPU，可按下节设置主机缓存。预填按请求组分块执行，长队列可能增加等待。第一次请求可能触发 JIT。联调应单独记录首次请求、缓存命中请求、短并发和长输入，保留实际响应的 token 计数、失败和取消记录。

在正式回放前重启服务并使用全新输出路径。通过 `python3 tools/plan.py client --engine cloudsllm --out "$RUN/profile"` 查看完整 AgentX 命令。服务计数覆盖整个进程生命周期，不能直接用于单独正式阶段的计分。只有两端都有同机真实接受、同一负载的完整正式记录，才能比较每卡吞吐。

## 可选调度与计算路径

同一组八个进程需要采用相同参数。从启动进程继承下列环境变量，保存每次的实际取值和构建版本。以下新路径默认关闭，独立上卡检查通过后再选择。

| 参数 | 行为与核验 |
|---|---|
| `--prefill-batch 4` | 在总预填预算内一次处理最多四行。行长相同，不填充虚假 token，先完成到达快照边界的尾段。解码批量小于活跃上限的四分之一时，每轮允许一次预填 |
| `CLOUDSLLM_REFILL=1` | 允许一组长输入尚未完成时按队列顺序补空位。每推进一次正文最多补入一组，已有尾段先处理完。保留原活跃上限和整条请求的页预算 |
| `CLOUDSLLM_WIDE4=1` | [宽块配置](fast-prefill.md)允许无人竞争的一条正文一次处理 8192 或 16384 行。配合 `CLOUDSLLM_LONG_PREFILL=4096` 和相应的 `--prefill-chunk`。进入解码或有其他请求时回到普通上限 |
| `CLOUDSLLM_DRAIN4=1` | 宽块模式下，若已有解码只剩少量输出，先给它们最多 `--decode-interval` 轮验证，再推进单条等待的正文。每轮仍按真实接受数提交 |
| `CLOUDSLLM_LONG_PREFILL` | 普通上限按本轮起点加总预算估计最长跨度。跨度超过 262144 时默认上限 1024 行。设为 2048 时，跨度不超过 524288 可用 2048 行。设为 4096 时，这一档可用 4096 行，更长时最多用 2048 行。仍受 `--prefill-chunk` 约束，大档可能触发全量交换 |
| `--dp-draft` | 草稿状态在 8 卡上复制，按真实请求行分配候选生成和块验证。通信补齐行只参加读取，不提交状态。随机数由 rank 0 在图外生成 |
| `--graphs N` | 给频繁出现的验证形状录制最多 N 个 CUDA Graph。批量精确匹配，跨度向上取整并按真实长度掩码。每张图独占临时内存池，使用同一流串行重放，不允许重叠 |
| `CLOUDSLLM_MOE_LAYOUT` | original、tiled、panel 或 prefill，详见 [MoE 实验](moe.md)。后三者在加载时转置存储，解码共享 tiled 路径 |
| `CLOUDSLLM_TENSOR_GATE=rows4:2048,4096` | 基础路径的 2048 或 4096 行启用[四分片 FP32 路由](router-rows.md)。ROUTER3=2 在 4096 行改用八分片，WIDE4 把同一选择扩展至单请求 8192 和 16384 行 |
| `CLOUDSLLM_TILED_INDEX=1` | 相邻四个预填位置或五个验证位置复用一组检索键，其他形状使用逐行算子 |
| `CLOUDSLLM_RADIX_TOPK=1` | 从交换得到的分片分数直接选出 2048 个位置。与全排序比较得分集合，并检查改变分片补齐宽度后相同键仍入选 |
| `CLOUDSLLM_RADIX_TOPP=1` | 在 FP32 概率上用整型质量累加求 0.95 分位边界，保留临界并列。与全排序比较截止概率 |
| `CLOUDSLLM_PEER_MIB=N` | 在每卡提供 N MiB 的共享工作区。小于等于该上限的合适张量使用 IPC 归约。其他形状或全组初始化失败时使用 NCCL |

短于或等于 2048 的跨度无需索引筛选，写 KV 后先同步，再枚举所有可见位置。所有跨度都按目标 rank 切分注意力头，通过 all-to-all 只传该 rank 需要的 12 个头。

## 计时与实验边界

`prefill_seconds_total` 和 `decode_seconds_total` 为 rank 0 的 CUDA 同流事件累计值，采用异步查询。区间从输入分发后开始，结束于采样或状态更新后。包括区间内的跨卡等待与主机发射空隙，排除请求解析、队列等待和网络发送。图捕获和 JIT 的首次耗时要单独报告。

仅在独立诊断时启用 `CLOUDSLLM_TIMELINE=1`，关闭图录制。每次调用按执行顺序打点，日志行 `gpu_pass` 保存阶段、批量、步长、最大跨度、总可见位置数、各阶段毫秒和总耗时。前后向投影和通信独立计时，`attention` 包含跨卡 KV 读取，`reduce` 含其他 rank 的等待。不要把这些分项视作硬件纯算力。显存使用需要包含 CUDA IPC 的原始分配，可从 NVML 获取。

客户端完成记录和服务端原生提交记录分别保存。阶段日志错误数包含 worker 上报的失败。AgentX 还会在解析时判定 `InvalidInferenceResultError`。计分器分别报告两类失败，并从有效响应中扣除两者。未在阶段日志中闭合的取消数不能用逐条导出推测。

## 两级前缀缓存

`--host-gib N` 限制每个 rank 为两级缓存申请的锁页内存，默认 0，最多 230 GiB。非零时为逻辑页编号保留固定的主机地址区间，首次换出到相应区域才分配内存。每页保存 24 层，每层有 8 行 E4M3 KV 和 BF16 检索键，合计 159,744 字节。启用时，主机逻辑页数量须大于 GPU 帧数。

GPU 持有所有活跃请求使用的页。只有不再被活跃请求引用且由检查点持有的完整页可以换出。恢复请求前先固定整个命中前缀，防止同一前缀内的页互相驱逐。先写回再换入，两步都排在推理流中。同一不可变页只需写回一次，最后一份引用释放时丢弃映射。新请求复用页号时不继承旧映射。

`--host-checkpoints M` 在 GPU 的状态槽之外，额外保留 M 个主机快照，默认 0。每份占 59,120,648 字节，含 69 个 KDA 状态、卷积历史、草稿的 5 层环形缓冲和有效长度。其容量从上述 N GiB 内预扣。达到快照上限时，优先淘汰已有更长后继的旧快照，其次用最近最少使用顺序。即使工作集很大，检查点命中也需要完整 token 比较。

主机换页的同流耗时计入 `host_io_seconds_total`。主机快照的载入与保存单独计入 `host_checkpoint_io_seconds_total`。两项均采集 rank 0 的 CUDA 事件，包含首次分配期间的流等待。GPU 本地复制不计入主机指标。

当 `CLOUDSLLM_RADIX_TOPK=1` 时，可选 `CLOUDSLLM_PUSH_SCORES=1` 为每卡额外分配 512 MiB 的 IPC 空间，仅发送各请求按页取整后需要打分的部分。每行至少保留 2048 个位置供选择，掩码列为负无穷。超过工作区容量自动使用全量交换。`CLOUDSLLM_DSA=softmax` 与 `CLOUDSLLM_DSA=fused` 分别切换两种[紧凑注意力路径](compact-attention.md)。参见[长上下文诊断与硬件估算](diagnostics.md)。
