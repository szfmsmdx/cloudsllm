# DCP8 预填：用 FP8 键交换代替稠密分数交换

仅在 SM103a、单请求预填且可见跨度为 2049 至 524288 时启用。INDEX3 原生处理 2048 / 4096 行；配合 WIDE4 可一次处理 8192 / 16384 行。八个 rank 必须设置相同的环境变量、按相同顺序调用。默认由 [Retriever](../src/paged.cpp) 使用原实现。

| 开关 | 行为 |
|---|---|
| `CLOUDSLLM_INDEX3=1` | 每次预填检查形状。满足条件时，当前 rank 只计算自己负责的查询。 |
| `CLOUDSLLM_WIDE4=1` | 允许额外两档预填行数。必须同时开启 INDEX3 才会调度到 FP8 检索；不改变短块、混批和验证分派。 |
| `CLOUDSLLM_INDEX3_NCCL=1` | 强制在普通分配上做 NCCL AllGather。未附加对称缓冲时也用此路径。 |
| `CLOUDSLLM_INDEX3_TRACE=1` | rank 0 在首个索引层打印实际分派、步长和通信方式。 |
| `CLOUDSLLM_INDEX3_AUDIT=1` | 仅诊断：从开启后首次命中的块逐层抽样。同一页池每个 DSA 层最多一次，需额外集合通信和同步，不用于计时或捕获。 |
| `CLOUDSLLM_SCORE5=1` | INDEX3 使用多播且本地跨度 L 是 256 的倍数时，启用 DeepGEMM SM100 打分。否则仍走 INDEX3。 |
| `CLOUDSLLM_SCORE5_AUDIT=1` | 仅诊断：逐层重建原始 INDEX3 面板，对比所有 FP8 查询字节、FP32 权重与打分位模式。另计显存、集合通信与同步，不用于捕获或计时。 |
| `CLOUDSLLM_PICK3=1` | 需 `SHORTLIST_TOPK=1` 并且本块命中 INDEX3。在各跨度使用行内共享的候选列表；关闭即用原选择器。 |
| `CLOUDSLLM_PICK3_AUDIT=1` | 每次命中 PICK3 都用原选择器重跑同一份 FP8 分数，逐个比较 ID 及顺序，检查回退标志。仅在不计时、不捕获的诊断块打开。 |

```text
当前层先写回 BF16 索引键和原有压缩 KV
 ├─ Q 和头权重：只投影本卡 1/8 行 → 按头量化 Q、缩放权重
 └─ K：按页表取本卡交错的 1/8 键 → 按键量化 → 八卡发布
     → SM103a 打分，按实际位置屏蔽未来和补齐项
     → 只选本卡 1/8 行的 Top-2048
     → 原有 KV gather、紧凑注意力和头交换
```

**和独立检索基准的区别**：直接消费本卡查询的 ID，不需要复制全体查询的 ID。查询固定等分，未使用 DeepGEMM 的任务表；热路径完全在 C++/CUDA 内。持久索引保持 BF16，支持原换页、前缀共享、回退和同快照对照。切换时已有 KV 和递推状态仍反映产生它们的执行路径；测累积偏差需从相同初态重新执行。

[量化与打分](../src/index3.cu)以 128 个本地键为一块，每块 16384 字节 E4M3 和 512 字节 FP32 比例。Q 比例按头向上取 2 的幂，头权重按原门值乘 1/√32、舍入 BF16 后乘 Q 比例与 1/√128。首选在 TP 对称缓冲内直接多播，每层写前、发布后、释放前都同步。最大临时键面板 66 MiB；仍保留本卡的 FP32 打分矩阵。

**ID 契约**：令 L 为单 rank 键跨度，向上按 128 对齐。位置 i 的编码是 `(i % 8) * L + i / 8`（整数除法）；-1 表示无效。打分、[选择](../src/select.cu)和 [gather](../src/dcp.cu) 用同一个 L。先解出 owner 和局部逻辑位置，再查物理页表。

**选择器**：编译 `SHORTLIST_TOPK=1` 时，默认对 L 在 4096、16384、40960 起始的各 512 行增量窗口内采用固定分段候选，其余沿用现有选择器。开启 [PICK3](../src/index4_pick.cuh) 后，各段共享一行 7168 个候选位置；先按段记录实际写入区间，再在片上按原段序重排，保留原先的同分和输出顺序。总候选不足 2048 或超出 7168 时，对该行执行完整精确选择。切换 PICK3 仅影响选择过程，不改变缓存布局。

## SCORE5：保留原 ID 顺序，用 DeepGEMM 打分

[原生实现](../src/index5.cu)编译时调用已安装的 DeepGEMM SM100 MQA 模板，不经 Python 或运行时 JIT。使用的头文件需提供 `sm100_mqa_logits_core_impl` 与对应的 `MQALogitsSharedStorage`；不同 DeepGEMM 版本可能不兼容。默认构建不依赖这些头文件。

```sh
make -f tools/gpu.mk -j8 FLASHINFER=1 QA_RMS=1 SHORTLIST_TOPK=1 SCORE5=1
export CLOUDSLLM_FI_LIB="$PWD/build/gpu/qa-rms/shortlist/flashinfer"
export CLOUDSLLM_INDEX3=1 CLOUDSLLM_WIDE4=1 CLOUDSLLM_PICK3=1 CLOUDSLLM_SCORE5=1
```

可用 `DG_INCLUDE` 覆盖编译时的 DeepGEMM、CuTe 与 CUTLASS 头文件根目录。引擎在首个命中块打开 `$CLOUDSLLM_FI_LIB/score5.so`；也可用 `CLOUDSLLM_SCORE5_LIB` 指定该文件的完整路径。命中条件但未能加载时会报错。关闭 SCORE5 恢复原路径，无需迁移持久缓存。

```text
BF16 查询、头门、本卡交错键
 → 同一次量化和多播，直接写 K[8,L,128] 和比例[8,L]
 → 148 个 CTA 均分 [键 owner, 本卡 4 行查询, 256 键] 任务
 → DeepGEMM：E4M3 点积 → ReLU → FP32 加权和 → 比例与因果掩码
 → 原地址 scores[8,n,L] → 原选择器 → 原 ID 顺序
```

按 owner 划分任务是为了直接产出选择器的输入，不额外转置整张分数矩阵。设某行查询全局位置为 u，owner 为 r，本地列 j 可见的条件是 `8*j+r <= u`。调度器把上界换成整数除法 `j < (u+8-r)/8`，交给核心写入负无穷。所有补齐列都会写出。无论哪条路径，临时键面板都只占每键 132 字节。

在原八卡绑核启动器下执行 [index5_check.py](../tests/index5_check.py)，参数为 `--library "$CLOUDSLLM_FI_LIB/_cloudsllm.so"`。比较两种布局下的逐字节键、比例与多播结果，逐位比对完整 logits、逐位置比对 PICK3 返回的 ID。输出中的 `pack_us`、`score_us`、`score_pick_us` 依次为打包、打分、打分加选择，每个数组按 [INDEX3, SCORE5] 排列。后两项读取本地重建的完整面板；打包计时含本卡多播写入，不含跨卡同步。

## 宽块的单卡容量

T 是本次预填行数，P 为已提交前缀。每卡一次投影 n = T/8 行，以同一份页表打包所有键，产生形状为 [8, n, L] 的本地 FP32 分数，L = 128 × ceil((P + T)/1024)。只在后续 KV gather 和紧凑注意力中分为 256 行的小块。最大可见跨度 524288 时：

| T | 本卡查询 n | FP32 分数 | PICK3 工作区 | ID 输出 |
|---:|---:|---:|---:|---:|
| 8192 | 1024 | 2 GiB | 64 MiB | 16 MiB |
| 16384 | 2048 | 4 GiB | 128 MiB | 32 MiB |

这些是单项容量，不是整模峰值。最大分数元素下标为 2³⁰ − 1，但字节数恰好达到 2³²；容量按 64 位计算。PICK3 每行预留 65536 字节，最多 128 个段描述符和 7168 对分值与 ID。关闭 PICK3 或开启影子诊断时工作区需兼容旧选择器，上表两档最多分别需 143663104 和 287326208 字节。多播键面板容量只取决于跨度，与 T 无关。

## 验证

在包含 DeepGEMM 和 SGLang 的 B300 对照镜像，按项目约定绑定各 rank 的 NUMA 本地 CPU 后执行：

```sh
torchrun --standalone --nproc-per-node=8 tests/index3_check.py --library "$LIB"
```

[独立检查](../tests/index3_check.py)使用合成数据，按物理页打乱后验证有效键、Q、头权重及打分与参考一致，逐行核对 ID 合法、唯一、分数与真正 Top-K 相同；同分时不依赖返回顺序。八进程同时核对多播和本地打包的字节。单进程可用 `python3` 代替 `torchrun ...`，只模拟八个键发送端。

编入 PICK3 时，独立检查还会验证新旧选择器的 ID 顺序及重放结果。整模诊断在目标预填前打开对应开关，执行后立即关闭。只写统计量，不导出张量。

- `CLOUDSLLM_INDEX3_AUDIT`：每个 rank 抽取中间连续 8 个查询，将同一组投影和页表交给原生 BF16 打分。rank 0 每层记录一条 `index3_audit`，其中 `hits/valid` 是与 BF16 参考的集合重合率，`min_overlap` 是该层最差单行，`score_rel_l2` 是有效区打分的相对 L2。
- `CLOUDSLLM_PICK3_AUDIT`：覆盖所有行。rank 0 每层记录一条 `pick3_audit`，`ids` 是 8 卡检查的 ID 总数，`short` 和 `overflow` 是不足或超出行容量的行数，`fallback_rate` 是两者之和除以当前预填行数。结果仍交给原有紧凑注意力消费。

### WIDE4 无模型回归

在 `SHORTLIST_TOPK=1` 构建上，用项目的八卡绑核启动器执行 [宽块检查](../tests/index_wide4_check.py)，参数为 `--library "$LIB"`。脚本无需导入 SGLang 或 DeepGEMM，自行切换 WIDE4 检查禁用分支。两档各测空前缀、32K、128K、320K 以及总长 524287、524288。单进程可用 `python3 tests/index_wide4_check.py --library "$LIB"` 抽测部分 rank，不覆盖多播。

宽块只运行一次打分；测试对照端每次取 512 行，用既有 4096 入口和偏移后的前缀，逐片比较量化、权重和打分。另核对完整因果掩码、原选择器的 ID 顺序、torch.topk 分值、工作区前后哨兵和八卡多播字节。输出的 `score_us`、`stock_us`、`pick_us` 分别计打分、原选择器和 PICK3，不含投影、量化或通信。
