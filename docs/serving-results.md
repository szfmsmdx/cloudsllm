# 长短请求混跑：cloudsllm 和 SGLang

2026-12-29，单机 8 × NVIDIA B300，Kimi K3.1 Pro + DFlash2。两套引擎先后独占同一台机器，使用同一份[权重、分词器和容器镜像](../benchmarks/agentx.json)。cloudsllm 采用 [`6700d9c` 的动态预填配置](https://github.com/szfmsmdx/cloudsllm/blob/6700d9c3dfcd526d4bdc089b049b72a41ed70853/docs/fast-prefill.md)，SGLang 使用镜像内的 `41208373c`。表中数字来自该实验提交，不代表主线的默认设置。

## 长提示处理中，短请求能不能先返回？

先后发出三条请求，不等上一条返回。三条全部结束后，重发相同的长提示。两边的实际发起偏差都小于 3 ms，前三条都没有缓存命中，最后一条都命中了 327,680 个 token。

| 发起时间 | 输入 → 输出（token） | cloudsllm TTFT (s) | SGLang TTFT (s) | cloudsllm TPOT (ms) | SGLang TPOT (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 s | 327,784 → 64 | 12.716 | 15.970 | 15.46 | 100.63 |
| +1 s | 98 → 16 | 0.271 | 14.970 | 10.95 | 127.09 |
| +3 s | 103 → 16 | 0.182 | 12.968 | 10.87 | 60.39 |
| 三条结束后 | 327,784 → 16 | 0.181 | 0.728 | 22.76 | 116.78 |

```text
cloudsllm   2 × 16K → 短① → 3 × 16K → 短② → 15 × 16K → 104
SGLang     20 × 16K → 104 + 98 + 103 合批
```

cloudsllm 在第 1.435、3.345 秒完成两条短请求。SGLang 跑完 20 个正文块后，三条请求几乎同时返回首段文字。两端都完成了 4 条请求、输出 112 个 token，总耗时分别为 14.214 和 24.792 秒。

大块也有代价。cloudsllm 固定 4K 时，第一条短请求只等 0.176 秒，动态分块反而多等了 95 ms。相应地，长请求的首帧从 22.760 秒提前到 12.716 秒。这个调度器只能在块之间切换请求。

## 短请求每半秒来一条

长请求保持 327,784 → 64。从第 1 秒起，每隔 0.5 秒发一条短题，共 24 条，每条生成 32 个 token。不再重发长提示。两端各完成了 25/25 条请求，输入 330,292 个 token，输出 832 个，均零命中。实际发起偏差不超过 1.1 ms。

| 指标 | cloudsllm | SGLang |
| --- | ---: | ---: |
| 长请求 TTFT (s) | 19.888 | 16.008 |
| 长请求 TPOT (ms) | 16.58 | 129.91 |
| 短请求 TTFT 均值 / P90 (s) | 0.184 / 0.289 | 9.258 / 13.858 |
| 短请求 TPOT 均值 / P90 (ms) | 53.40 / 64.70 | 146.87 / 203.89 |
| 全部完成 (s) | 20.933 | 24.193 |

cloudsllm 处理短请求时把长正文切成了更小的块，整轮用了 36 个 4K 块和 11 个 16K 块。24 条短请求都在长请求首帧前完成，代价是长请求首帧比 SGLang 晚 3.880 秒。SGLang 先跑完 20 个 16K 块，再把 25 条请求合成一个 2,612 行的批次。

这一轮单独启动、预热和排空。预热也按 0.5 秒间隔发 24 条不同短题，长提示改用倒序数字。P90 只在本轮 24 条短请求内计算，对从 0 开始的排序位置 `(24 − 1) × 0.9` 做线性插值。

## 怎样复现这两组输入

长提示按以下方式生成。两条短提示依次为 `Describe how to add 27 and 4.` 和 `Explain the pattern 2, 4, 8, 16.`。每条消息只含一轮 user 文本，开启 thinking，使用相同的聊天模板。

```python
series = " ".join(str(i) for i in range(256)) + " "
prompt = "Read this sequence: " + series * 640 + ". What is the sum of 27 and 1?"
```

第二组沿用长提示，短提示改为以下 24 条。预热时将 `i + 11` 换成 `i + 61`。

```python
for i in range(24):
    a = i + 11
    text = (f"Describe how to add {a} and 4. Show each step." if i % 2 == 0
            else f"Explain the pattern {a}, {a+3}, {a+6}, {a+9}. What comes next?")
```

- 共用 TP8 / DCP8 / EP2，最大活跃请求 48，整网 CUDA Graph 关闭，DFlash2 每轮真实验证 5 个位置。温度 1、top-p 0.95，忽略 EOS，按表中长度停止。
- cloudsllm：本机 HTTP/SSE，`--prefill-chunk 16384 --prefill-batch 4 --decode-interval 4 --graphs 0`。单条正文优先 16K，竞争时退回普通块，优先完成短尾。种子 42，主机缓存预算 230 GiB/rank。
- SGLang：Offline Engine，含分词，不经过 Dynamo。`--chunked-prefill-size 16384 --prefill-decode-interval 16 --prefill-decode-interval-min-bs 30`，KV 上限 1,048,576 token。种子 8831，未开启 HiCache。
- 第一组先用倒序数字和另外两道短题预热。SGLang 预热三条合批，cloudsllm 预热块间插入。权重就绪后首次预热，长请求首帧分别是 cloudsllm 60.186 秒、SGLang 38.684 秒。表中取预热后一次完整运行。
- TTFT 从每条请求发出计到首个非空文本帧，包含推理文本。TPOT =（请求结束时刻 − 首帧时刻）÷（输出 token 数 − 1），包括成块返回与收尾。总耗时从第一条发出计到最后一条结束。

这两组输入只比较指定到达节奏的延迟。持续并发下的有效输出吞吐按[独立的 AgentX 评测](benchmark.md)计算。
