# 八卡诊断与硬件耗时估算

本页所有任务单独运行，禁止和计分服务争用 GPU。先按[模型探针](probe.md)准备真实权重和索引。运行目录为仓库根目录。需要 Linux、CUDA 13、八张可互访的 B300、PyTorch 和 NCCL。

## 单卡算子

```sh
make -f tools/gpu.mk -j8
export PYTHONPATH="build/gpu:."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
LIB=build/gpu/_cloudsllm.so
nvcc -std=c++20 -O3 -arch=sm_103a -Iinclude --shared -Xcompiler -fPIC \
    src/dcp.cu tests/dcp_test.cu -o build/libdcp.so
python3 tests/dcp_check.py build/libdcp.so
python3 tests/index_bench.py build/libdcp.so
python3 tests/select_check.py --library "$LIB" --bench
python3 tests/nucleus_check.py --library "$LIB" --bench
python3 tests/stage_check.py --library "$LIB"
python3 tests/compact_attention_check.py --library "$LIB" --graph
```

- 检索测试逐项核对 8 个所有者的写入、FP8 读回、索引分数与行掩码。基数选择覆盖全屏蔽、临界并列、混合长短行和 1M 上下文。只要结果读取了未写入的尾部，填入的正无穷就会触发错误。
- 主机测试置换 GPU 帧和主机页，搬运 24 层全部 KV 和索引键，覆盖原缓冲后再逐字节核对。设备到主机和主机到设备分别记录时间。
- [四分片 FP32 门控](router-rows.md)使用单独的八卡差分测试。旧的单卡 `python3 tests/router_check.py "$MODEL"` 只用于复查 BF16 乘法候选的误差。该候选未通过概率阈值，服务端已禁用。
- 其他独立测试见 [MoE](moe.md)、[注意力](compact-attention.md)和 [IPC 归约](../tests/reduce_notes.md)。

## 全网长输入

```sh
export PYTORCH_ALLOC_CONF=expandable_segments:True
export CLOUDSLLM_RADIX_TOPK=1
torchrun --standalone --nproc-per-node=8 tests/distributed_draft_check.py \
    --draft "$DRAFT" --draft-index build/draft.tsv --model "$MODEL" --graph --bench
torchrun --standalone --nproc-per-node=8 tools/batch_probe.py \
    --model "$MODEL" --index build/text.tsv --draft "$DRAFT" --draft-index build/draft.tsv \
    --batch 48 --chunk 2048 --prefix 4096 32768 131072 --graph --host-check \
    >build/probe.log 2>&1
```

可用 `--input` 传入含 `input_ids` 的短输入 JSON，再用 `--expected` 传入来自同一输入的 16 个独立 top-1 ID。诊断打印相同位置的计数。新路径出现差异时保留结果并回退到单变量对照。

长输入探针从零状态逐步增长一个合成前缀，各行从同一检查点分叉再输入各不相同的 62 个尾部 token。这样一个五位置验证块就会跨页。依次检查短提交回滚、跨卡一致性、真实草稿与补正、主机换回和图回放。回滚测试的 1、3、5 仅为状态单测输入，不参与投机性能或接受率统计。图回放与普通模式使用相同的随机数和起点，比较完整块和下一步目标分布。

`--host-check` 在相邻两次检验间重排物理页，并在每个活跃草稿分区选一行，覆盖其 GPU 状态，从主机恢复后按字节核对。再执行相同输入，验证 logits 和输出 ID。计时采用预先准备好的合成输入，不计网关、排队和 tokenization。共享前缀压测无法反映自然请求分布。

`--compare-chunks` 在最后一个前缀后追加诊断。使用同一批 4096 个合成 token，分别执行 4×1024、2×2048 和 1×4096。每次从相同快照恢复，覆盖后缀页，计时含草稿缓存更新。先预热一轮，再轮换顺序测三轮。每轮取八卡中最慢的墙钟时间，输出原始样本及中位数，同时记录相对 1024 分块的末位置 logits 余弦和 top-1 一致性。要求批量至少 32，最长前缀距上下文上限至少 4096。后缀覆盖发生在所有原检查完成以后。

## 实测带宽和分项时间

```sh
torchrun --standalone --nproc-per-node=8 tools/node_probe.py >build/node.log
python3 tools/stage_report.py --node build/node.log --log build/probe.log
```

节点探针取 8 张卡各自重复测量的中位数，再取 8 卡中位数。前向的 `gpu_pass` 只记录 rank 0 同流 CUDA 事件，计时完成后再汇总临时保留的路由 ID。输出只含聚合计数。各分项必须和整段时间闭合。

| 分项 | 理想用时估算及单位 | 已知遗漏 |
|---|---|---|
| HBM | 稠密权重、每层较忙 EP 的活跃专家权重和一次读写的 FP32 KDA 状态字节数，除以实测读写 TB/s | 每个权重按读一次计，忽略工作区、重读与 KV |
| 矩阵乘 | 本地投影、路由后的专家、检索、注意力和输出的 FLOP，除以实测大矩阵 BF16 TFLOP/s | 忽略块尾浪费、非矩阵运算、解包、草稿和 FP32 门控 |
| 通信 | 归约按环等效总线字节，分头和分数交换按平均出站字节。分别除以节点大包 GB/s 后相加 | 忽略小包延迟、IPC 随机读和 logits 收集 |
| 换入换出 | 页数乘以每页字节数，主机状态快照按每次 59,120,648 字节另计，分别除以各方向实测 GB/s | 主机首次申请锁页、NUMA 和地址分散会影响结果 |

启用行分片时，`gate_gather_rows` 表示每卡贡献的路由行数，每行传 16 个 FP32 表示的专家 ID 和 16 个 FP32 权重。按八卡 AllGather 折算。若记录中有 `ffn_rs_layers`，只对这些层扣除重复升维，按 FP32 ReduceScatter 和 BF16 AllGather 计算通信量。旧日志缺少这两个字段时均按 0 处理，使用旧版本且打开过分片的结果应另外核对。

报告中 `resource_floor_ms` 取上述前三项的最大毫秒数，表示假定完全重叠、仅考虑列出工作量的估算。带宽来自节点实测，不是厂商峰值。真实路径可能具有更好的局部性，也可能被同步、带宽竞争或不规则形状限制。判断还剩多少空间时同时列出测量条件、各阶段实际耗时和估算缺口。
