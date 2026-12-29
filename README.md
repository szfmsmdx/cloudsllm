# cloudsllm

为单机 8×NVIDIA B300 上的 Kimi K3.1 Pro 开发专用推理引擎。第一个目标是用真实 DFlash2 验证，在原版 AgentX 56 并发下超过同机 Dynamo + SGLang 的单卡有效输出吞吐。随后在相同延迟与成功率约束下比较可持续并发。

**当前进入八卡联调阶段。** 已实现 [C++20 / CUDA 短输入前向与投机验证探针](docs/probe.md)、[MXFP4 分组专家](docs/moe.md)、KDA 状态提交、模型索引和离线计分。[八卡流式服务](docs/service.md) 已接入跨卡分页、连续批处理和前缀复用，尚无正式胜负结论。目标与实验约定见 [AGENTS.md](AGENTS.md)。

复现 2048 / 4096 行预填时，先看[八卡快速预填配置及回退](docs/fast-prefill.md)。常规服务配置见[分层缓存与启动参数](docs/service.md#长输入候选配置)。可选[本地专家算子](docs/flashinfer.md)与[四分片 FP32 门控](docs/router-rows.md)独立启用。[八卡诊断](docs/diagnostics.md)覆盖容量、回滚、换页、投机验证及各阶段耗时。长上下文服务保持 `--graphs 0`，整网验证图只做独立诊断。

## 本地测试

需要 C++20 编译器、Make 和 Python 3.9 以上版本。基础测试使用标准库和合成数据。安装 gateway/requirements.txt 后同时运行 HTTP 集成测试。

```sh
make test
make sanitize
```

| 入口 | 验证范围 |
|---|---|
| [page_pool.hpp](include/cloudsllm/page_pool.hpp) | 64-token 逻辑页、不可变前缀共享、预留与部分提交、引用回收。调用方负责 GPU 同步和递推状态恢复。 |
| [mxfp4.hpp](include/cloudsllm/mxfp4.hpp) | 路由专家矩阵向量乘的 CPU 参考。按组解包 E2M1 权重和 E8M0 尺度，使用双精度累加，结果转为 FP32。 |
| [inspect_model.py](tools/inspect_model.py) | 对照固定快照检查模型和草稿配置、权重索引摘要、每层张量与分片的映射。 |
| [plan.py](tools/plan.py) | 打印基准服务端及回放客户端命令。不会启动服务、发压或下载模型。 |
| [score.py](tools/score.py) | 核对 AgentX 的逐请求记录、汇总和阶段日志，输出单轮指标。 |

## 检查模型

[agentx.json](benchmarks/agentx.json) 固定本项目采用的模型、草稿、轨迹版本及基线镜像摘要。上游运行未指明主模型 revision。评测双方复用相同的本地快照，包括 tokenizer 和模板代码。

如果只检查元数据，将主模型的 `config.json`、`model.safetensors.index.json` 和草稿的 `config.json` 分别放到对应目录。层号从 0 开始。以下示例检查完整索引并显示首个 DSA 层。

```sh
python3 tools/inspect_model.py .local/model .local/draft --layer 3
```

完整数据就位后，可在 Linux 的快照根目录运行 `sha256sum -c /path/to/cloudsllm/benchmarks/snapshots.sha256`。清单的相对路径为 `model/`、`draft/`、`dataset/`。其中大文件散列来自固定版本的公开 LFS 元数据，索引核对不代表已验证每个分片的实际内容。

## 核对基准命令

以 [InferenceX #448192 实际启动记录](https://inferencex.semianalysis.com/api/v1/reproduce?id=448192) 和 [C56 设置](https://github.com/SemiAnalysisAI/InferenceX/blob/91fa223c1323cd426fada8ae1981c535ffc50ab7/inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/kimik3.1/sglang/b300-fp4/agentx/agg-variants.yaml#L193-L214) 为起点。保留 TP8、EP2、DCP8、运行上限 48 和块验证宽度 5。去掉上游模拟接受环境，采用本机地址和本地挂载路径，省略集群遥测端点。上游榜单分数不能直接作为真实接受对照。

```sh
python3 tools/plan.py frontend
python3 tools/plan.py worker
python3 tools/plan.py client --engine sglang --out runs/sglang-56/aiperf_artifacts
python3 tools/plan.py client --engine cloudsllm --out runs/cloudsllm-56/aiperf_artifacts
```

这些是供核对的命令模板。实际启动前需具备以下环境。

- 单机共享网络命名空间，etcd 监听回环地址 2379。基线容器只读挂载主模型到 `/model`、草稿到 `/draft`，提供独立可写的 `/logs`。核查 NUMA、主存额度、互联和功率限制。
- 独立的 Python 3.11 客户端环境，按[上游依赖](https://github.com/SemiAnalysisAI/InferenceX/blob/91fa223c1323cd426fada8ae1981c535ffc50ab7/inferencex-e2e/infx/bench/agentic/requirements.txt)安装 AgentX Harness 1.0.14。提前在隔离的离线缓存中准备固定版 tokenizer 和完整 Weka 062126 数据集，确认加载 393 条轨迹。核查模型代码后再启用远程代码加载选项。
- 两边向客户端提供端口 8000 的流式 chat 和端口 7500 的指标。客户端只切换输出目录与预期指标前缀。两组分开运行，检查工作进程环境、实际生效参数和接受分布。命令生成器无法验证远端进程。
- [AgentX 并发](https://inferencex.semianalysis.com/infx/agentx/methodology)指活跃会话数。每轮独立预热，预热宽限 3,600 秒，正式窗口 3,600 秒。仅在第二阶段使用 `--concurrency` 变更并发。

## 离线计分

```sh
python3 tools/score.py runs/sglang-56/aiperf_artifacts --phase-log runs/sglang-56/benchmark.log
```

输入为同一次运行的 `profile_export.jsonl`、`profile_export_aiperf.json` 和客户端阶段日志。主指标用有效响应的服务端输出 token 总数除以导出时长和 8。TTFT 分档只看缓存读取为零的请求，TPOT 按每条有效响应的生成时间除以输出 token 数减一计算，排除输出不足两个 token 的请求。比率为 0 到 1 的小数。

正式回放发生上下文溢出跳过，或被标成成功的请求输出为零时，工具会报错。未提供阶段日志时，含取消的成功率为 `null`。空分档不推断是否达标。计分工具只输出统计结果，模型质量、投机接受策略、资源一致性和队列稳定性需另行核验。
