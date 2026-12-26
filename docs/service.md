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

## 状态与调度

- 每个物理页对应 64 个逻辑位置，位置按序号模 8 分片。每个 rank 保存每页 8 行 FP8 紧凑 KV 以及 BF16 检索键。检索器跨卡交换分数，按全局 top-2048 选键，再通过 IPC 读取目标 KV。序列末尾不可见位置在打分和 softmax 时屏蔽。
- 只有逐 token 相等的已提交前缀才可命中。共享完整页时一同复制 KDA 状态、卷积历史和草稿环形缓存。检查点在 256 的倍数处建立，至少保留最后一个输入 token 重算。活跃请求独占状态槽。
- 第一个输出直接从主模型抽样。每轮验证一个锚点和四个真实草稿候选，提交锚点与实际接受的候选，再抽样补正或奖励 token。接近上下文尾部而不足 5 个位置时，直接调用主模型采样。输出达到客户端请求上限就结束，未发送的候选不进入用量。
- `--chunked` 开启分块 KDA 预填，状态以 FP32 保存，矩阵运算存在 BF16 舍入差异。关闭此开关可用逐步递推做对照。短验证始终保留逐步回滚路径。
- 默认关闭 MoE 路由诊断。仅在独立诊断时设置 `CLOUDSLLM_MOE_PROFILE=1`，该选项会同步设备并影响计时。

## 使用边界

当前是文本推理原型。KV 和检查点存于 GPU，未实现完整主机换入换出。预填按请求分块执行，长队列可能增加等待。第一次请求可能触发 JIT。联调应单独记录首次请求、缓存命中请求、短并发和长输入，保留实际响应的 token 计数、失败和取消记录。

在正式回放前重启服务并使用全新输出路径。通过 `tools/plan.py replay --engine cloudsllm --out "$RUN/profile"` 查看完整 AgentX 命令。服务计数覆盖整个进程生命周期，不能直接用于单独正式阶段的计分。只有两端都有同机真实接受、同一负载的完整正式记录，才能比较每卡吞吐。
