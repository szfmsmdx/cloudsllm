"""Compare the 16-token BF16 prefill to the standalone FP32 recurrence on CUDA.

From the repository root on B300 (one GPU, no model required):
  nvcc -std=c++20 -O3 -arch=sm_103a --shared -Xcompiler -fPIC -Iinclude \
    src/kda.cu src/kda_prefill.cu -o build/libkda.so
  PYTHONPATH=. python3 tests/kda_check.py --library build/libkda.so
  PYTHONPATH=. python3 tests/kda_prefill_check.py --library build/libkda.so --bench

Optionally add --first-shard "$MODEL/model-00001-of-000096.safetensors" to the
last command to test layer-0 parameters with synthetic hidden states. Timing
reports the median of seven CUDA event samples, each averaging ten CUDA graph
replays of the recurrence alone. These measurements exclude model projections
and collectives and cannot predict service throughput.
"""
import argparse
from pathlib import Path
import statistics

import torch

from tools import kda
from tools.weight_map import read_header


def run(kernel, x, p, initial, label, slots=None, bench=False):
    serial, blocked = initial.clone(), initial.clone()
    expected = kernel.forward(x, p, serial, slots=slots)[0]
    actual = kernel.prefill(x, p, blocked, slots=slots)
    torch.testing.assert_close(serial.history, blocked.history, atol=0, rtol=0)
    if slots is not None:
        idle = torch.ones(initial.memory.shape[0], device=x.q.device, dtype=torch.bool)
        idle[slots.long()] = False
        torch.testing.assert_close(initial.memory[idle], blocked.memory[idle], atol=0, rtol=0)
        before, after = serial.memory[slots.long()], blocked.memory[slots.long()]
    else:
        before, after = serial.memory, blocked.memory

    def relative(a, b):
        return float(torch.linalg.vector_norm(a.float() - b.float()) /
                     torch.linalg.vector_norm(a.float()).clamp_min(1e-12))

    y_err, s_err = relative(expected, actual), relative(before, after)
    print(f"{label} relative L2: output={y_err:.6g} state={s_err:.6g}")
    if not (y_err <= 0.007 and s_err <= 0.004):
        raise AssertionError("KDA chunk recurrence exceeded the output or state error limit")
    if bench:
        # Synthetic inputs for measuring only the KDA recurrence, without
        # QKV/forget projections, output GEMM or tensor-parallel collectives.
        for name, launch in (("serial", lambda: kernel.forward(x, p, serial)),
                             ("chunk", lambda: kernel.prefill(x, p, blocked))):
            for _ in range(3):
                launch()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                launch()
            graph.replay()
            torch.cuda.synchronize()
            times = []
            for _ in range(7):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(10):
                    graph.replay()
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end) * 100)
            print(f"{label} {name} median_us={statistics.median(times):.2f}")


def synthetic(kernel, bench):
    def rand(*shape):
        return torch.randn(*shape, device="cuda")

    for batch, steps, bias in [(1, 1, -1), (2, 15, -1), (1, 16, -2), (1, 17, -10),
                               (2, 255, -1), (1, 2048, -2), (1, 2048, -10),
                               (1, 2048, 1000), (1, 2048, -1000)]:
        shape = (batch, steps, 12, 128)
        x = kda.Projected(*(rand(*shape).bfloat16() for _ in range(5)),
                          rand(batch, steps, 12).bfloat16())
        p = kda.Parameters(rand(3, 12, 128, 4) / 2, rand(12) / 2, rand(12, 128) + bias,
                           rand(128))
        slots = torch.tensor([3, 0], dtype=torch.int32, device="cuda") if batch == 2 else None
        n = 4 if batch == 2 else 1
        initial = kda.State(rand(n, 12, 128, 128) * .03, rand(n, 3, 3, 12, 128).bfloat16())
        run(kernel, x, p, initial, f"B{batch} T{steps} bias={bias}", slots,
            bench and steps == 2048 and bias == -2)


def checkpoint(kernel, shard):
    index = {name: (dtype, shape, start, length)
             for name, dtype, shape, start, length in read_header(shard)}
    data = torch.from_file(str(shard), size=shard.stat().st_size, dtype=torch.uint8)

    def read(name):
        dtype, shape, start, length = index["language_model.model.layers.0.self_attn." + name]
        return data[start:start + length].view({"BF16": kda.BF, "F32": kda.FP}[dtype]).view(shape)

    layer = kda.Shard(read, rank=7, world=8, device="cuda")
    hidden = torch.randn(1, 2048, kda.HIDDEN, device="cuda", dtype=kda.BF)
    run(kernel, layer.project(hidden), layer.params, kda.State.zeros(1, 12, "cuda"),
        "checkpoint-layer-0-rank-7 T2048 synthetic hidden states")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--first-shard", type=Path)
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(2811)
    torch.set_num_threads(2)
    kernel = kda.Cuda(args.library)
    with torch.cuda.stream(torch.cuda.Stream()):
        synthetic(kernel, args.bench)
        if args.first_shard:
            checkpoint(kernel, args.first_shard)
        torch.cuda.synchronize()
