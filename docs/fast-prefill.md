# B300 单机八卡：大块预填路径

使用 [服务启动说明](service.md) 的权重索引和模型目录。选择已验证的 Kimi K3.1 Pro / DFlash2、TP8、DCP8、EP2 和 5 位置验证。使用 SM103a 且八卡 P2P、NVLink 多播可用的机器；每个进程在首次 CUDA 操作前按本机拓扑绑核。

007 的验证规约、混长检索、图捕获和调度开关见[高并发验证](verify7.md)。

## 编译与启动

使用锁定的 K3.1 专用镜像（PyTorch 2.14.1+cu130），需要 `flashinfer.kda.RecurrentKDAPrefillWrapper` 和镜像自带的 SM103a 专用库。通用 [FlashInfer 桥](flashinfer.md)的安装示例不保证这两个接口可用。每个 rank 先选定本地设备。以下设置对八个 rank 一致。

在引擎根目录执行。若已有完整的 `CLOUDSLLM_FI_PACKAGE`，保留原值。否则只在新目录内为当前镜像的两个提供库与 cubins 建立链接。

```sh
set -eu
site=$(python3 -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
export LD_LIBRARY_PATH="$site/tvm_ffi/lib:$site/nvidia/nccl/lib:$site/torch/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
if [ -z "${CLOUDSLLM_FI_PACKAGE:-}" ]; then
    provider="$site/flashinfer_jit_cache/providers/sm103a/jit_cache"
    CLOUDSLLM_FI_PACKAGE=$(mktemp -d)
    export CLOUDSLLM_FI_PACKAGE
    for name in fused_moe_trtllm_sm100 mxfp8_quantization_sm100; do
        test -s "$provider/$name/$name.so"
        ln -s "$provider/$name/$name.so" "$CLOUDSLLM_FI_PACKAGE/"
    done
    test -d "$site/flashinfer_cubin/cubins"
    ln -s "$site/flashinfer_cubin/cubins" "$CLOUDSLLM_FI_PACKAGE/cubins"
fi
make -j8 test
make -j18 -f tools/gpu.mk FLASHINFER=1 QA_RMS=1 SHORTLIST_TOPK=1
export CLOUDSLLM_FI_LIB="$PWD/build/gpu/qa-rms/shortlist/flashinfer"
export PYTHONPATH="$CLOUDSLLM_FI_LIB:$PWD/tools:$PWD"
export CLOUDSLLM_MOE_LAYOUT=flashinfer CLOUDSLLM_FI_PRECISION=k31
export CLOUDSLLM_FI_ROUTE=k31 CLOUDSLLM_FI_REDUCTION=k31
export CLOUDSLLM_TENSOR_GATE=rows4:2048,4096
export CLOUDSLLM_RADIX_TOPK=1 CLOUDSLLM_RADIX_TOPP=1
export CLOUDSLLM_TILED_INDEX=1 CLOUDSLLM_PUSH_SCORES=1 CLOUDSLLM_DSA=softmax
export PYTORCH_ALLOC_CONF=expandable_segments:True
export CLOUDSLLM_STABLE_CDF=1
export CLOUDSLLM_KDA3=2 CLOUDSLLM_INDEX3=1 CLOUDSLLM_TAIL3=1 CLOUDSLLM_MIX3=2
export CLOUDSLLM_ROUTER3=2 CLOUDSLLM_MX3=1 CLOUDSLLM_PICK3=1
export CLOUDSLLM_REFILL=1 CLOUDSLLM_LONG_PREFILL=4096
```

服务参数与 [长输入候选](service.md#长输入候选配置) 一致：`--active 48 --pages 159952 --states 240 --chunked --dp-draft --graphs 0 --host-gib 230 --host-checkpoints 1024 --prefill-chunk 4096 --prefill-batch 4 --decode-interval 4 --seed 42`。主机缓存预算按每个 rank 计算。开始计时前检查各卡都已完成冷启动注册，禁用所有 `_AUDIT` 和 `_SHADOW` 诊断开关。先用不同内容的 4K 块、短尾和真实草稿验证完成预热。首次 4096 行预填时，rank 0 应已输出 `[arena3] TP8 NVLS 142 MiB attached`，并报告 `mix=101 fused_add=85 ffn_shards=92`。

## 分派与回退

| 控制项 | 选中路径 | 退回 |
|---|---|---|
| [KDA3](kda3.md) | 2：预填联合投影，单请求用 FlashInfer 递推，多请求用原生递推 | 1 只用原生；0 原路径 |
| [INDEX3 / PICK3](index3.md) | 1 / 1：单请求 2048 或 4096 行 FP8 检索、按块筛选并精确选择 | PICK3=0 退回上一选择器；INDEX3=0 使用 BF16 |
| [TAIL3 / MIX3](residual3.md) | 1 / 2：预填分片 FFN 尾部和前缀融合，仅在 2048 或 4096 行启用 | 各自设 0；MIX3=1 会改变验证路径，仅作诊断 |
| [ROUTER3](router3.md) | 2：融合路由，4096 行按八卡各 512 行分工 | 1 维持四分片，0 原路径 |
| [MX3](mx3.md) | 1：对已覆盖的形状使用等价的 MXFP8 量化核 | 0 原核 |
| STABLE_CDF | 1：单行 FP32 词表扫描复制为双行，取第一行 | 0 只用于复现原来的单行不稳定 |

**服务保持 `--graphs 0`。** KDA3 在加载前注册的固定形状递推图不受此开关影响。整网验证图改用每个形状独立的临时内存池，B=48 的三个桶通过了回放对照；各图需要保留各自的显存，在长短混跑中还要计入新形状的首次录图开销。修改开关后重新启动，不能在已捕获的图上热切换算子。

这些是显式配置。新进程将各项算子开关设 0 可回退到原计算路径；建议继续启用固定 CDF。保留默认的检查点、KV 格式和实际草稿验证，不能用模拟接受长度替换测试。

## 8K / 16K 单请求正文

先按上面的 4K 配置准备环境，**在启动前**额外设置：

```sh
export CLOUDSLLM_WIDE4=1 CLOUDSLLM_LOCAL_KV4=1
export CLOUDSLLM_LATENT4=1 CLOUDSLLM_LATENT4_IMPL=nvls CLOUDSLLM_GATE4=1
export CLOUDSLLM_REDUCE4=1 CLOUDSLLM_MLA4=1 CLOUDSLLM_MLA4_PACK=1
export CLOUDSLLM_MLA4_SMALL=1
export CLOUDSLLM_DRAIN4=1
```

把服务命令的 `--prefill-chunk 4096` 改成 `--prefill-chunk 16384`；普通上限 `CLOUDSLLM_LONG_PREFILL=4096` 不变。每卡初始化 562 MiB 对称缓冲和 [FI 工作区](flashinfer.md#wide4-单请求长预填)，需预热大块、普通 4K 和短尾。启动时核对 `[arena3]` 的实际大小，首个大块检查 `[fi4]`、`[latent4]` 和 `[residual3]`。各开关默认为关，修改需重启。

```text
已准入一条正文，无其他活跃或排队请求，块末不超过 524288
  → 不跨 256 对齐的快照边界，在预算内优先取 16384、其次 8192
  → KDA 整块递推；DSA 按 FP8 Top-2048 取数，[稀疏 MLA](mla4.md) 直接读取多播后的 FP8 KV
  → 每 12 层的首层走原 NCCL；另外 85 层将注意力输出直接写进对称区，原位 NVLS 规约
  → AttnRes 更新前缀 → [分片降维、量化](latent4.md) → 专家 → 分片尾部
  → 真实草稿更新完成后再检查队列
有竞争、正文不够、跨度越界，或进入尾段、解码和验证
  → 普通上限和原验证路径
```

MLA4_SMALL 把同一稀疏注意力路径扩展到竞争时的单请求 2K / 4K 预填。要恢复原小块计算，仅将该开关设为 0；批量矩形和验证形状不受影响。

DRAIN4 只影响单条等待正文与少量剩余解码相遇的情形。没有排队、所有解码都用真实草稿验证且剩余输出不超过 5 × 解码轮次上限时，给解码最多 `--decode-interval` 轮机会。仍有解码时，正文退回普通上限。大块提交后不能从中间抢占，短请求最坏仍要等当前大块完成。可用 `CLOUDSLLM_PLAN4_LOG=1` 逐块记录行数、起点和竞争状态。

注意力规约只借对称区的前段。第 0、12、…、84 层的输出会成为后续仍在使用的前缀，不能被同层 FFN 覆盖。MLP 使用独立的残差输出区；数据与信号分开。门控只改变 GEMM 的计算次序：从原始 BF16 输入和权重直接得到 FP32 分数，偏置只改变专家选择，归一化权重仍取无偏分数。要复核差异，在诊断轮单开 `CLOUDSLLM_GATE4_AUDIT=1`；不要与要求 FP32 原路径逐位相同的 ROUTER3 审计混用。

临时禁用宽块，恢复 `--prefill-chunk 4096`。若还要回收静态分配，关闭 WIDE4 和附加开关后重启。切换带宽方案时保持 KDA、索引、真实草稿验证与缓存预算一致。

## 独立开关：FP8 打分、共享专家与混合负载

沿用上面的八卡 16K 配置。以下改动各自默认关闭，八个 rank 必须使用一致配置。只在进程启动前选择开关。启动时 Gloo 校验通信、模型路径相关选项和审计模式。仅用 NCCL 交换索引、没有 TAIL3 和宽块 LOCAL_KV4 时，不再申请对称区。

### FP8 打分

按[索引说明](index3.md)加 `SCORE5=1` 编译，然后设置 `CLOUDSLLM_SCORE5=1`。本地跨度按 256 对齐且多播可用时，量化核直接把键和缩放写到两片连续地址，不再转置打分输出。单独做正确性诊断时用 `CLOUDSLLM_SCORE5_AUDIT=1`。恢复原打分时只需关闭这两个运行选项。

### 共享专家与规约并行

`CLOUDSLLM_SHARED5=1` 仅适用于 FlashInfer K31 路径，要求宽块单请求、8K 或 16K、分片 FFN 尾部、BF16 专家输出直接写入对称区且当前流不在录图。首个命中块应打印 `[shared5] T=16384 overlapped_layers=92 fence=1` 或对应的 8192 行记录。

```text
路由专家写完本卡输出
   ├─ 主流：共享专家 gate/up → SiTU → down → 写本卡共享结果
   └─ 旁流：路由分片 reduce-scatter + RMSNorm
               ↓ 主流等待旁流完成
          八卡栅栏保证各卡共享结果可见
               ↓
          升维 → 合并共享结果与残差
```

时间线的 `reduce` 只计主流仍需等待的时间与额外栅栏。比较时应把投影、专家和规约一起看。要恢复串行，设 `CLOUDSLLM_SHARED5=0`。

### 路由前端与量化并行

在上述 8K / 16K 配置上同时开启 `CLOUDSLLM_SHARED5=1` 和 `CLOUDSLLM_FRONT6=1`。八卡都需选用 K31、LATENT4 的 NVLS 分支、八分片 ROUTER3 和 GATE4，且 FI 宽块容量能容纳当前整块。FRONT6 默认关闭。条件不满足、整网录图或打开 LATENT4 / GATE4 / ROUTER3 审计、MX3_SHADOW 时，保留原分派。

```text
每卡投影本地 T/8 行 → 八卡确认上一轮读完
  ├─ 旁流：32 个 CTA 量化 MXFP8、发布量化值和 E8M0
  └─ 主流：BF16 门控投影 → FP32 路由 → 发布全局 ID 和归一化权重
          ↓ 主流等旁流完成 → 八卡确认两片数据可见
      本地 FI 读共享专家临时区，写路由专家输出区
          ↓ FI 读完后，SHARED5 才能复用临时区和旁流
```

该路径取消了量化面板的本地复制，以及将专家 ID 转为 FP32 再 AllGather 的步骤。首次命中检查 `[front6] T=16384 blocks=32` 或对应的 8192 行记录。先用 `CLOUDSLLM_FRONT6_AUDIT=1` 单独诊断，检查 92 层的 `mx_exact=1 routes_exact=1 fi_exact=1`。它用相同激活和 FI 配置重跑原版，对比量化字节、缩放、路由 ID、FP32 权重和本卡 FI 的 BF16 结果。测速时关闭审计，保持专家策略不变；量化和路由有重叠，应合看投影、路由与专家时间。仅关闭 FRONT6 即可恢复原前端。

### 有解码请求时的预填预算

`CLOUDSLLM_OVERLAP5` 只调整调度，不创建 CUDA 流。要求开启 REFILL、WIDE4、普通上限 4096 且服务的预填预算至少 8192。竞争分支只允许一条正文待预填、所有解码都走投机验证，且当前不是尾段。除 sustained 的有限例外，出现排队就退回普通块。

| 值 | 竞争时的行为 |
| --- | --- |
| `0` 或未设置 | 维持原来的 DRAIN4 和普通块上限。 |
| `balanced` | 最多连续解码 `--decode-interval` 轮，正文最多取 8192；若有新请求排队，结束额外的解码等待。 |
| `throughput` | 不额外增加解码轮数。解码请求少于活跃上限的四分之一时，允许正文使用完整预算。 |
| `sustained` | 沿用 throughput 的解码限制。已补入过一批、下一块必须推进已开始的正文时，若队列里的请求数既小于预填行预算又不超过空闲槽位，仍可取宽块。否则回退。 |

所有大块都保留检查点边界和 524288 上限。块内不可抢占；用 `CLOUDSLLM_PLAN4_LOG=1` 核对动作。切回 `0` 不改变模型、采样、缓存、打分和共享专家配置。

## 006：专家分块、规约流水与短请求准入

以 16K 配置为基础，先启用 SCORE5、SHARED5 和 sustained，再按需开启以下各项。保持 K31 路由、真实五位置验证和相同预填预算。所有开关在各个 rank 同步设置，修改后重启服务。

```sh
export CLOUDSLLM_SCORE5=1 CLOUDSLLM_SHARED5=1 CLOUDSLLM_OVERLAP5=sustained
export CLOUDSLLM_FI_TACTICS="$PWD/benchmarks/b300-k31-fi6.txt"
export CLOUDSLLM_PIPE6=1
export CLOUDSLLM_FRONT6=1
```

**专家分块。** [分块表](../benchmarks/b300-k31-fi6.txt) 仅适用于本仓 [固定镜像](../benchmarks/agentx.json)、B300、K31 和 PDL 关闭的组合。每行依次是行数、tile 和 tactic。初始化时依照当前提供库检查每一项是否合法；没列出的形状仍由库选择。T=1 的单 token 前向保留默认算法。小批次的舍入次序可能变化。更换设备或库版本后，取消 `CLOUDSLLM_FI_TACTICS` 并重新测量。配对测试在 eager 前向之间切换 `CLOUDSLLM_FI_BASELINE6=1` 可跳过已载入的表，不会改变已捕获的图。

**规约流水。** PIPE6 把 8K / 16K 注意力输出按 4096 行切成 2 / 4 片。旁流完成一片规约并发出事件后，主流就能计算对应的 AttnRes。等待最后一片后才把缓冲交给 FFN。需要 REDUCE4、分片 FFN、融合残差及原位输出；未满足条件、图捕获中或遇到每 12 层的快照边界时，保留原路径。检查日志中 `[pipe6]` 的 `overlapped_layers=85`。单独禁用时设置 `CLOUDSLLM_PIPE6=0`。

**短请求准入。** 在 sustained 的 16K 正文提交前，`CLOUDSLLM_LAST6=1` 允许再检查一次队头，最多补入一个可在一轮完成预填的短提示（1–256 token）。它必须满足行数、页、空槽和解码批量限制；队头不符合时不跳过、不等待。把一次验证移到该短提示与正文之间，只有下一轮仍有可处理的短尾才抵扣一次验证等待。每个正文块最多这样补一次。用 `CLOUDSLLM_PLAN6_LOG=1` 核对入队与提交时间；关闭 LAST6 即恢复 005 的准入规则。
