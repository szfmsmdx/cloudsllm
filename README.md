# cloudsllm

cloudsllm 是为 Kimi K3.1 Pro 写的文本推理引擎，运行在单机 8 张 NVIDIA B300 上。C++20 和 CUDA 负责模型前向、请求调度、KV 缓存和 DFlash2 投机解码。Python 网关提供流式文本接口。

[启动服务](docs/service.md) · [性能对比](docs/serving-results.md) · [算子选项](docs/prefill-options.md) · [参与开发](CONTRIBUTING.md)

## 处理 320K 长提示时，短请求要等多久？

用[实验 004](https://github.com/szfmsmdx/cloudsllm/tree/6700d9c3dfcd526d4bdc089b049b72a41ed70853) 先发一条长请求，第 1 秒和第 3 秒各发一条短请求。三条都完成后，再发一次相同的长提示。下表是预热后从各自发出请求到收到第一段文字的时间。

| 请求 | 输入 → 输出（token） | cloudsllm | SGLang |
| --- | ---: | ---: | ---: |
| 长请求 | 327,784 → 64 | 12.716 s | 15.970 s |
| 短请求① | 98 → 16 | 0.271 s | 14.970 s |
| 短请求② | 103 → 16 | 0.182 s | 12.968 s |
| 重复长提示 | 327,784 → 16 | 0.181 s | 0.728 s |

cloudsllm 在 16K 预填块之间处理短请求。本轮两条短请求都在长请求返回首字前完成。SGLang 把它们和长提示的最后 104 个 token 一起处理。两端都输出了 112 个 token，四条全部完成分别用时 **14.214 秒、24.792 秒**。

**每半秒来一条短请求。** 这次只发一条长请求，从第 1 秒起再发 24 条短请求，每条生成 32 个 token。[005](https://github.com/szfmsmdx/cloudsllm/tree/14e23327fcab1b8758fdba13803298f18772d926) 优先让长请求按 16K 分块推进。[006](https://github.com/szfmsmdx/cloudsllm/tree/a69f920f781fdb5aee0cebb4c2b9677b643d2021) 加快了预填，还在提交长块前多看一次队头，让刚到的短请求有机会先返回首字。每种配置独立启动两次，表中是预热后两轮的实测范围。

| 1 长 + 24 短 | cloudsllm 005 | cloudsllm 006 | SGLang |
| --- | ---: | ---: | ---: |
| 长请求首帧 | 15.544–15.758 s | 14.605–14.613 s | 15.920–16.008 s |
| 短请求首帧 P90 | 0.793–0.807 s | 0.556–0.561 s | 13.769–13.858 s |
| 短请求 TPOT P90 | 104.17–106.02 ms | 120.28–120.30 ms | 202.09–203.89 ms |
| 全部完成 | 16.532–16.937 s | 15.612–15.631 s | 24.193–25.109 s |

25 条都完成，按两轮均值算，006 比 SGLang 少用 **36.6%** 的时间。与 005 相比，短请求首字来得更早，但后续每个 token 的耗时 P90 多了约 15 ms。

两组都在同一台机器上测试，cloudsllm 走本机 HTTP/SSE，SGLang 走包含分词的 Offline Engine。第一组首次预热时，cloudsllm 的长请求首帧更慢（60.186 秒，SGLang 38.684 秒）。[分轮结果、预填性能和测试配置](docs/serving-results.md)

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
- [八卡诊断](docs/diagnostics.md)覆盖换页、回滚、投机验证和分段计时。[AgentX 评测](docs/benchmark.md)单独核算 56 并发下的有效输出吞吐；这两组短测都不计入该成绩。
