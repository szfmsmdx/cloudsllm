# Kimi K3.1 Pro 可选 FlashInfer 路由专家

仅替换 [MoE](moe.md) 的本地专家计算。cloudsllm 继续负责路由、共享专家、跨卡归约、注意力、投机验证和请求调度。默认构建无需 FlashInfer。可选构建也必须在加载模型前显式选择后端和精度。

## 构建与检查依赖

在项目根目录使用[八卡探针](probe.md)的 Linux、PyTorch 和 CUDA 13.0 环境。另需 OpenSSL 3 的 libcrypto。开发头文件放在其他前缀时设置 `OPENSSL_DIR`。以下版本对应 [0.7.2 低层启动器](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.2/csrc/trtllm_fused_moe_kernel_launcher.cu#L5763-L5947) 和 [SM103a 预编译包](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.2/flashinfer/__main__.py#L727-L790)。此接口依赖 TVM FFI 参数顺序，升级版本需重新核对。

在已有合适 PyTorch 的独立环境安装依赖。[cubin](https://flashinfer.ai/whl/flashinfer-cubin/) 与 [SM103a 算子](https://flashinfer.ai/whl/cu130/flashinfer-jit-cache-sm103a/) 发布在 FlashInfer 自有索引。已有对应包可跳过以下联网命令。

```sh
python3 -m pip install 'apache-tvm-ffi==0.1.11' 'flashinfer-python==0.7.2'
flashinfer install-cubin-wheel
flashinfer install-jit-cache-wheel --cuda-version cu130 --mode minimal --sm sm103a
```

之后可离线验证和编译。准备脚本要求新目录，建立本机软链接并写入 `provider.json`。构建和运行期间保持已安装文件不变。

```sh
export CLOUDSLLM_FI_LIB="$PWD/build/gpu/flashinfer"
export CLOUDSLLM_FI_PACKAGE="$CLOUDSLLM_FI_LIB/package"
python3 tools/prepare_flashinfer.py "$CLOUDSLLM_FI_PACKAGE"
export TVM_FFI_DIR="$CLOUDSLLM_FI_PACKAGE/tvm_ffi"
make -f tools/gpu.mk FLASHINFER=1 flashinfer-cpu-test
make -f tools/gpu.mk FLASHINFER=1 -j8
```

- [准备脚本](../tools/prepare_flashinfer.py)读取本机 wheel 元数据。它核对 TVM 头文件与库、`flashinfer-jit-cache-sm103a==0.7.2+cu130` 中两个动态库的 RECORD 和[官方 batched GEMM 清单摘要](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.2/flashinfer/artifacts.py#L143-L176)。这些检查以可信的本机安装为前提。运行时只从指定目录读取 cubin，按启动器提供的 SHA-256 逐个校验，无在线回退。
- 同版本的定制编译版可能改变接口、可用形状或数值行为。若使用自编译的 MoE 动态库，准备时另传 `--custom-moe "$MOE_SO" --sha256 "$TRUSTED_SHA256"`，摘要应来自可信构建记录。此路径不提供独立量化库，不能选 `mxfp8` 诊断模式。定制版和原版结果需分开验证和记录。**标准发行版的实机兼容性仍需验证。**
- CPU 测试用模拟启动器检查参数、错误传播、临时内存和路径限制，并独立验证字节重排、SiTU 与分片求和。它不执行真实 GPU 算子。只需单卡测试时，完整版编译可以换为 `make -f tools/gpu.mk FLASHINFER=1 flashinfer-adapters`。
- 默认的 `make -f tools/gpu.mk` 仍输出 `build/gpu/_cloudsllm.so`。加开关后，所有对象和动态库都在 `build/gpu/flashinfer`。自定义 `OUT` 时相应调整路径。

## 单卡正确性和计时

先按[模型检查流程](../README.md#检查模型)核验本机快照，将 `MODEL` 指向该目录。只向测试进程暴露一张空闲 B300。第一条命令使用随机输入、真实 checkpoint 权重和 gate。第二条强制覆盖 EP 边界，顺序计算八个分片再求和。

```sh
CUDA_VISIBLE_DEVICES=0 python3 -B tests/flashinfer/bench.py "$CLOUDSLLM_FI_PACKAGE" \
    --model "$MODEL" --layer 1 --precision k31 --tokens 5 64 65 73 74 240 2048 4096 --graph
CUDA_VISIBLE_DEVICES=0 python3 -B tests/flashinfer/bench.py "$CLOUDSLLM_FI_PACKAGE" \
    --model "$MODEL" --layer 1 --precision k31 --tokens 5 74 --fixture --all-ranks --verify-rows 5
```

默认检查前 3 行。比较同一路由权重下的两种 FP32 参考。第一种按指定格式量化输入和中间激活，并模拟 FC2 输出的 BF16 舍入，第二种从解码后的 MXFP4 权重直接做浮点计算。`vs_expected.rel_L2` 的局部筛查阈值为 MXFP8 3%、BF16 1%，`vs_unrounded` 单独报告量化影响。重放测试还检查完全远端的路由输出为零，恢复原路由后输出一致。阈值仅用于单层排错，仍须检查全模型的候选、回滚、投机接受与最终质量。

`default` 和 `graph` 的 `median_ms`、`mean_ms` 为预热后 CUDA 事件的中位数和均值，`host_mean_ms` 含末尾同步。范围含路由编码、输入转换、专家计算和本地加权。排除 gate、投影、权重加载、跨卡通信和直接 BF16 输出转回 FP32 的拷贝。`--all-ranks` 只模拟分片求和。这些数字不能折算为服务吞吐。

## 在八个 rank 启用

完成[探针](probe.md)的权重索引与输入准备后，使用同一组环境变量启动所有 rank。切回原实现时应在新进程恢复默认模块路径并取消 `CLOUDSLLM_MOE_LAYOUT`。

```sh
export PYTHONPATH="$CLOUDSLLM_FI_LIB:$PWD"
export CLOUDSLLM_MOE_LAYOUT=flashinfer
export CLOUDSLLM_FI_PRECISION=k31 CLOUDSLLM_FI_ROUTE=k31 CLOUDSLLM_FI_REDUCTION=k31
torchrun --standalone --nproc-per-node=8 tools/network_probe.py \
    --model "$MODEL" --index build/text.tsv --input "$INPUT" \
    --draft "$DRAFT" --draft-index build/draft.tsv --verify-steps 16 --generate 16 --graph
```

每个 rank 持有 448 个专家，W1、W3 切 768 行，W2 切 768 列。每次传入 16 个专家并直接重排到最终位置，各层共用一个临时工作区。gate 对 896 个专家取全局 top-16，先归一化，再按 EP 偏移筛选。SiTU 两个限幅参数为 4 和 25。各 rank 的局部和转成 FP32 后沿用原八卡归约。

`k31` 使用 BF16 乘数、FP32 输出的降维投影，然后每 32 个值量化为 MXFP8。权重保留原始 MXFP4。下表的 T 是切成工作区小块前的整次调用行数。三个开关须一起选 `k31`。

| T | 传给启动器的路由权重 | 本地归约 |
|---|---|---|
| 1–64 | BF16，与全局编号打包 | 取回 FC2 的 BF16 行，用 FP32 累加 |
| 65–73 | 独立 FP32 数组 | 同上 |
| ≥74 | 独立 FP32 数组 | 库内归约为 BF16，再转 FP32 |

可单独诊断激活 `bf16`、`mxfp8`（BF16 输入经库量化）、`front`（FP32 投影后量化），配合路由 `bf16`、`fp32` 或 `packed` 和归约 `bf16` 或 `fp32`。诊断配置的精度和结果须与 `k31` 区分。

只支持一进程一卡，同一条串行 CUDA 流。首次加载专家层会检查验证宽度、阈值边界、若干预填形状和全远端路由。缺库、接口不兼容、工作区不足或检查失败时终止，不自动回退。其他形状在首次执行时仍可能报错，图捕获前需先预热实际形状。

默认 `CLOUDSLLM_FI_CAP=4096`，可设 240–8192。每 rank 的 `CLOUDSLLM_FI_ARENA_MIB` 默认 2048，允许 128–8192，另有输入、输出和路由缓冲区。默认关闭 PDL。可选调优时给单 rank、单层、单模式的真实权重测试加 `--tune 8`，将输出保存后用 `python3 tests/flashinfer/tactics.py INPUT OUTPUT` 生成配置。仅当复测有提升时才会写入。换库或改变输入分布应重新测量。默认不设置 `CLOUDSLLM_FI_TACTICS`。

## WIDE4 单请求长预填

启用上面的 `k31` 配置后，在八卡初始化和执行时均设：

```sh
export CLOUDSLLM_WIDE4=1 CLOUDSLLM_TENSOR_GATE=rows4:2048,4096
export CLOUDSLLM_ROUTER3=2 CLOUDSLLM_MX3=1 CLOUDSLLM_TAIL3=1
```

```text
B=1，T=8192 或 16384
  → 每卡计算 T/8 行 FP32 门控，融合 Top-16，AllGather 全局路由
  → 每卡量化全部 T 行 latent；若开启 LATENT4，则只计算、量化本卡 T/8 行再多播
  → EP2 × TP4 计算本地专家
  → FI 直接写本卡 BF16 [T,3584] 对称区
  → NVLS 分片规约与投影
```

[LATENT4](latent4.md) 开启后，FI 直接接收已有的 MXFP8 面板和尺度。门控可单独用 `CLOUDSLLM_GATE4=1` 改为 BF16 输入、FP32 输出的矩阵乘法。权重和输入本来就是 BF16，累加顺序会影响边界专家选择。关闭后仍先把两个输入提升到 FP32。

16K 单发只用于已量化输入、独立 FP32 路由权重、FI 本地 BF16 归约。不开 TAIL3 时保留原 FP32 输出和归约入口。常规形状、混批和验证仍受原 `CLOUDSLLM_FI_CAP` 控制。

| `CLOUDSLLM_FI_WIDE_CAP` | 8192 / 16384 行的 FI 次数（每层） | 共用工作区默认值，MiB/卡 |
|---:|---:|---:|
| 16384（默认） | 1 / 1 | 5120 |
| 8192 | 1 / 2 | 3072 |
| 4096 | 2 / 4 | 2048 |

显式 `CLOUDSLLM_FI_ARENA_MIB` 优先。容量和工作区在加载权重时确定，所有层串行复用；工作区不足直接报错。在首层预检中给直写目标填入 NaN，再核对两档全量结果的有限性和返回地址。查 `fi072_ready` 的 `wide_cap`、`peak_preflight_bytes`；运行时查 `[fi4]` 的 `T`、`launch`、`calls`、`arena_used` 和 `direct_bf16`，不要仅按启动开关判断。

单层先用八卡同机启动器执行 [wide4.py](../tests/flashinfer/wide4.py)：

```sh
PYTHONPATH="$CLOUDSLLM_FI_LIB:." torchrun --master-addr=127.0.0.1 --nproc-per-node=8 \
    tests/flashinfer/wide4.py "$MODEL"
```

使用真实门控、降维及专家权重和合成 BF16 隐态。比较四、八分片与原全量门控，核对量化和尺度字节，再对同一批输入按 4096、8192 和整块执行本地 FI。每卡报告工作区使用量、七轮 CUDA 事件中位数和整块相对 4096 分片的误差；局部相对 L2 筛查阈值为 0.005。计时含路由编码、量化、专家及 BF16 写回，不含门控、降维和跨卡通信。成功标记为 `WIDE4 front: pass`。显存受限可传 `--cap 8192 --arena-mib 3072`，保留 16K 输入但不测试 16K 单发。
