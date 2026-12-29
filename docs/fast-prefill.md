# B300 单机八卡：大块预填路径

使用 [服务启动说明](service.md) 的权重索引和模型目录。选择已验证的 Kimi K3.1 Pro / DFlash2、TP8、DCP8、EP2 和 5 位置验证。使用 SM103a 且八卡 P2P、NVLink 多播可用的机器；每个进程在首次 CUDA 操作前按本机拓扑绑核。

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

**服务保持 `--graphs 0`。** KDA3 在加载前注册的固定形状递推图不受此开关影响。整网验证图改用每个形状独立的临时内存池，B=48 的三个桶通过了回放对照；各图需要保留各自的显存，尚未在动态批量服务中验证。修改开关后重新启动，不能在已捕获的图上热切换算子。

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
