# 预填：从本地 FP8 面板直接做稀疏 MLA

`CLOUDSLLM_MLA4=1` 接管 B=1、T=8192/16384 且总跨度 ≤524288 的 [Retriever](../src/paged.cpp)。需以 `FLASHINFER=1` 构建并同时开启 `CLOUDSLLM_WIDE4=1`、`CLOUDSLLM_INDEX3=1`、`CLOUDSLLM_LOCAL_KV4=1`，挂好 562 MiB 宽档多播缓冲。PICK3 可选。2K/4K 需额外开关，验证、其他形状和默认关闭时仍走原路径。

```
INDEX3 / PICK3 → 每卡 n=T/8 行的 ID → int32 [n,1,2048]
各卡按页表取原始 FP8 KV → 多播 → 本卡面板 [8L/64,1,64,576]
吸收后的 BF16 Q → 限幅、转 E4M3，96 头补零到 128
    ↓
FlashInfer trtllm-gen 稀疏 MLA → BF16 [n,128,512]
    → 取前 96 头 → 原 V 投影与头交换
```

L 是单 owner 向上按 128 对齐的逻辑键行数。多播面板的行号就是 INDEX3 的有效 ID；ID **不是** 64 行一页的页号。每行按 `min(P + rank*n + i + 1, 2048)` 读取，后面的 -1 不参与计算。这里依赖 INDEX3 保证有效 ID 在前，所以不能直接给无序 ATen topk 用。面板发布完成后只读，最后一个消费者结束才经 `fence3()` 交还缓冲。

T=16384 时，每卡每层原先按 256 行分片展开的 BF16 选中 KV 共 4.5 GiB。新路径取消这部分写回及其后的两次 BMM 和显式 logits/probs 缓冲，用一次稀疏 MLA 调用代替。这里是累计逻辑写入量，并非峰值显存或实测 HBM 流量。

[适配器](../src/mla4.cpp) 单独编译为 `$CLOUDSLLM_FI_LIB/mla4.so`，使用 `$CLOUDSLLM_FI_PACKAGE/cubins` 和同一镜像的 sm103a `fmha_gen.so`。提供者路径默认取构建时的 Python 安装目录，迁移时可用 `CLOUDSLLM_MLA4_PROVIDER` 设置绝对路径。运行时只在 C++ 通过 TVM-FFI 调用，沿用当前流。临时空间为 256 MiB 及 n×128 个 int32 计数器。提供者加载失败或 ABI 不匹配直接报错。

## 并行选择和 KV 多播

`CLOUDSLLM_KV6=1` 只在 8K / 16K 单请求、八卡宽档多播、SCORE5 与 PICK3 均实际命中且已开启 LOCAL_KV4 时生效。默认关闭。SCORE5 要求 L 为 256 的倍数。每次调用前检查当前流；录图、强制 NCCL、短块、未命中上述任一条件时沿用原发布路径。

```text
打分完成 → 释放索引键面板 → 提前执行 KV 发布前的八卡栅栏
  ├─ 主流：PICK3 从本卡 FP32 分数选有序 ID
  └─ 旁流：8 个 CTA 按页表多播原始 FP8 KV
           ↓ 主流等待旁流 → 八卡确认所有写入可见
       已发布面板供 MLA4 或本地 gather 读取，末次读取后照常归还
```

只在八个 rank 的两次 eager 前向之间同步切换开关。每个页池首次命中各形状打印 `[kv6] T=… blocks=8`，逐轮查看 `CLOUDSLLM_INDEX3_TRACE=1` 下的 `local_kv4 … kv6=0/1`。对比时间时合看 TopK 和 attention：发布等待由前者计入。只关 KV6 即恢复串行。

诊断轮同时设置 `CLOUDSLLM_KV6_AUDIT=1`。每个命中层重跑原选择器核对 ID 顺序，按原 KV4 方法在每卡本地构造自己的分片，经 NCCL 汇总后与多播面板逐字节比较。检查每次宽块的 24 条 `kv6_audit` 都有 `kv_exact` 和 `ordered_ids_exact`。关闭审计后再测速。独立回归可用八卡执行 `tests/local_kv4_check.py --library "$CLOUDSLLM_FI_LIB/_cloudsllm.so"`，检查乱序页、因果尾部填充、最大跨度和写入边界。

## 融合 Q 打包

常规 GPU 构建已包含 `mla4_pack.o`。启用 `CLOUDSLLM_MLA4_PACK=1` 后，只有命中 MLA4 的行进入[打包核](../src/mla4_pack.cu)。直接读取 [96,n,512] 的 BMM 输出与 [n,96,192] 的最后 64 通道，一次写出 [n,128,576]。饱和 E4M3 转换合并限幅和舍入，同时把后 32 头写零。省掉 BF16 拼接、限幅临时量和全量预清零，不改变打分和选中 ID。

在 `CLOUDSLLM_MLA4_SMALL=0` 下单进程执行 `python3 -uB tests/mla4_pack_check.py`。测试覆盖随机输入与两侧全部 65282 种非 NaN BF16 编码，要求 128 个头每个字节与原路径相同，并检查输出缓冲边界。真实输入打开 `CLOUDSLLM_MLA4_AUDIT=1` 后同时检查全量打包结果；`mla4_pack_audit` 的 `bytes` 是八卡合计，非零差异会终止。

## 解码竞争时使用 2K/4K 分块

除以上开关外，T=2048/4096 还需同时启用 `CLOUDSLLM_MLA4_PACK=1`、`CLOUDSLLM_MLA4_SMALL=1`，不改变调度器选择的 T。T=2048 且跨度恰好为 2048 时，使用原有因果枚举，L=256，没有打分。其余小块必须来自 INDEX3 检索；无序 ATen topk、批量请求、verify、非宽档缓冲均维持原路径。

单进程执行 `python3 -uB tests/mla4_small_check.py`。脚本自行切换测试进程的六个开关，逐个关闭检查拒测，模拟 8 个物理页生产者。两档检查短因果、未对齐前缀、最大跨度、融合打包及官方 FI 输出位差。空前缀 2048 采用枚举公式，其他情况实际执行 stock 和 PICK3 两个选择器，比较 ID 顺序、有效区、因果和抽样 Top-K 分值。`local_bf16_us` 与 `mla_pack_us` 从已发布的本地面板和未拼接 Q 起算，不含发布和头交换；启用前仍需测含多播的整网。

## 验收

1. 在原生引擎同一环境单进程执行 `python3 -uB tests/mla4_check.py`。脚本先启动原生核，随后导入 FlashInfer 官方 Python 绑定，对有效 96 头的 BF16 结果逐位核对。包括首行长度 1、跨过 Top-K 的短前缀、两档正常预填及最大跨度。另与旧 gather + BF16 QK + softmax + PV 对比，合成输入要求相对 L2 < 0.15、余弦 > 0.99。
2. 真实输入只在待检预填开启 `CLOUDSLLM_MLA4_AUDIT=1`。检查 ID 有效区与尾部、输出有限性，按层汇总 `context_cos`、`rel_l2` 和 `max_abs`。若同时开启 `CLOUDSLLM_LOCAL_KV4_AUDIT`，也会执行 IPC 对照。MLA4 对 Q 额外量化，不能要求与旧 BF16 Q 路径逐位相同；需另对齐真实模型输出。
3. 关闭两个 AUDIT 后计时。单测的 `baseline_us` 从本地面板 gather 起算，`mla4_us` 含 Q/ID/长度准备和计数器清零，`kernel_us` 仅适配器调用。三者均不含 KV 多播、Q 和 V 投影、头交换。整网 A/B 从相同前缀快照重跑；`CLOUDSLLM_INDEX3_TRACE=1` 可查看首层命中。
