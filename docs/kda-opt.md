# KDA 定形算子验证

这三项实验默认关闭。使用单机 8 卡、每卡 12 个 128 维头的布局。设置 `CLOUDSLLM_KDA_OPT` 为表内名称的逗号分隔组合，在所有 rank 上使用相同取值并重启。空值和 `0` 保留原路径。重复、拼错或带空格的名称会使启动失败。启动日志中的整数为各选项位值之和。

| 选项 | 位值 | 进入条件 | 计算与存储 |
|---|---:|---|---|
| `prefill` | 1 | 开启分块预填，B=1，T=2048 或 4096 | 直接从 QKVG 投影的连续 `[B,T,4,H,D]` 缓冲区读取。在一个线程内完成衰减缩放和 MMA 装片，保持原来的乘法顺序、16 个 token 一块的递推和工作区大小 |
| `verify` | 2 | 验证 B=48，T=5 | 五次卷积复用八个输入位置。状态仍按时间顺序逐步计算，将输出归一化推迟到五步完成后。每个线程块同步 3 次，旧路径为 20 次 |
| `commit` | 4 | 提交 B=48，T=5 | 每个头分给四个线程块。每个线程负责连续四列、八行，复用衰减和键。FP32 状态和更新日志需对齐到 16 字节 |

其他形状保留原路径。预填没有引入新的精度模式，仍使用 BF16 MMA、残差修正和 FP32 持久状态。验证写入原格式的衰减、键和增量，保持原有 FP32 乘法舍入边界、FMA 和 warp 归约顺序。两种验证核和两种提交核可交叉组合。零长度不写状态，非法长度置错误标志且不改该行。卷积历史仍按原始投影和实际保留位置推进。

T=4096 的单层 QKVG 输出包含 48 MiB。直接读取可以省去一次 48 MiB 读和 48 MiB 写。实际节省的时间取决于缓存、布局和核函数排程。

## 单卡检查

先在仓库根目录运行 `make test` 与 `make sanitize`。以下任务需独占一张 B300，在服务和正式测量停止后运行。编译时保留寄存器和 spill 报告，避免使用 `--use_fast_math`。

```sh
set -e
mkdir -p build
nvcc -std=c++20 -arch=sm_103a -O3 -Iinclude -Xptxas=-v --shared -Xcompiler -fPIC \
    src/kda.cu src/kda_prefill.cu -o build/libkda-opt.so
export PYTHONPATH=.
LIB=build/libkda-opt.so
SHARD="$MODEL/model-00001-of-000096.safetensors"
python3 tests/kda_check.py --library "$LIB" --first-shard "$SHARD"
python3 tests/kda_prefill_check.py --library "$LIB" --first-shard "$SHARD"
python3 tests/kda_opt_check.py --library "$LIB" --first-shard "$SHARD" --bench
```

- 前两项保留逐步递推对 PyTorch、分块对逐步递推的原误差界限。第三项按字节比较基准与候选的输出、FP32 状态、卷积历史和完整分块工作区或验证日志。指定 `--first-shard` 会补测第一层 rank 7 的真实权重，隐藏向量仍为合成输入。
- 差分覆盖普通和极端衰减、稀疏槽、图回放时更换槽号和提交长度、0 至 5 的全部合法值、非法值 -1 与 6、拒绝后的补正。任一不符即停止，保留原路径。
- 第三项默认用同一库的原实现对照。可用 `--baseline PATH` 指定以相同编译参数构建的未改动库。单独定位时用 `--only prefill`、`--only verify` 或 `--only commit`。后两者的另一个阶段使用原核。
- `--bench` 在合成输入上交替运行基准和候选图。每条记录保留 10 组同流 CUDA 事件样本及 P50，单位为每层每次调用的微秒。每组轮换 4 份预填或 8 份验证状态。预填包括基准端的布局转换，另列的布局时间不可重复相加。验证和提交分开计时，提交分别测试交替 1 至 5 个位置和固定 5 个位置的算术量。两组数据只适用于算子诊断，不能用于接受率或服务吞吐。

## 八卡复测

在重复的单卡对照中稳定更快且通过全部相关差分后，再按[全网诊断](diagnostics.md)以完全相同的参数分别运行默认模式和选定模式，检查 B=1 的 2048 与 4096 步分块和 B=48 的五步验证。示例为 `export CLOUDSLLM_KDA_OPT=prefill,verify,commit`。任一选项未通过时，删除该选项再启动新进程。用 `unset CLOUDSLLM_KDA_OPT` 并重启可全部回退。

复核 `gpu_pass` 的 `stage_ms.kda`、`stage_ms.commit` 与总时长。KDA 分项还含输入和输出投影。验证真实草稿、补正、回滚和主机快照恢复后，再安排原版回放。
