# cloudsllm

cloudsllm 是为 Kimi K3.1 Pro 写的文本推理引擎，运行在单机 8 张 NVIDIA B300 上。C++20 和 CUDA 负责模型前向、请求调度、KV 缓存和 DFlash2 投机解码。Python 网关提供流式文本接口。

[启动服务](docs/service.md) · [性能对比](docs/serving-results.md) · [算子选项](docs/prefill-options.md) · [参与开发](CONTRIBUTING.md)

## 长上下文预填性能

两端在同一台 8 卡 B300 服务器上运行 Kimi K3.1 Pro，复用已有上下文的缓存，只处理新增的 token。下表为预热后单次前向的 GPU 耗时中位数（ms），K = 1024。

| 已有上下文 + 新增 | SGLang | cloudsllm | 相对 SGLang 耗时降低 |
| --- | ---: | ---: | ---: |
| 32K + 8K | 376.33 | **292.79** | 22.2% |
| 32K + 16K | 717.25 | **523.46** | 27.0% |
| 128K + 8K | 393.56 | **306.33** | 22.2% |
| 128K + 16K | 747.62 | **550.32** | 26.4% |
| 320K + 8K | 427.96 | **332.76** | 22.2% |
| 320K + 16K | 824.75 | **600.20** | 27.2% |

计时不含前缀构建、排队和采样。cloudsllm 使用[实验版本 bbe6546](https://github.com/szfmsmdx/cloudsllm/tree/bbe654688f39bc16d448c11be9e7ddffc9252254) 的[大块预填配置](https://github.com/szfmsmdx/cloudsllm/blob/bbe654688f39bc16d448c11be9e7ddffc9252254/docs/fast-prefill.md)并开启 [KV 多播与 TopK 并行](https://github.com/szfmsmdx/cloudsllm/blob/bbe654688f39bc16d448c11be9e7ddffc9252254/docs/mla4.md#并行选择和-kv-多播)。

## 运行

在 Linux 上[编译扩展、生成权重索引](docs/probe.md#准备)，然后[启动八卡后端和网关](docs/service.md#启动)。服务只监听本机。启动后可以直接发送一条请求：

```sh
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "moonshotai/Kimi-K3.1-Pro",
    "messages": [{"role": "user", "content": "Describe how to add 27 and 4."}],
    "stream": true, "stream_options": {"include_usage": true},
    "chat_template_kwargs": {"thinking": true},
    "temperature": 1, "top_p": 0.95, "ignore_eos": true, "max_tokens": 16
  }'
```

在返回流的末尾查看 `usage` 和缓存命中数。请求字段、推理文本和指标见[网关协议](gateway/protocol.md)。

## 开发

- 没有 GPU 也可以运行 `make test`。需要 C++20、Make 和 Python；装好 [HTTP 依赖](gateway/requirements.txt) 后还会测试流式网关。
- 主线支持[分层缓存和连续批处理](docs/service.md#长输入候选配置)、[MXFP4 专家](docs/moe.md)和[可选的 FlashInfer 后端](docs/flashinfer.md)。长上下文服务关闭整网 CUDA Graph 回放。
- [八卡诊断](docs/diagnostics.md)覆盖换页、回滚、投机验证和分段计时。[AgentX 评测](docs/benchmark.md)单独核算 56 并发下的有效输出吞吐。
