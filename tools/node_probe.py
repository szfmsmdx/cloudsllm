"""Measure sustained payload rates on the target host before starting either server.

Run with torchrun --standalone --nproc-per-node=8 tools/node_probe.py.
All workers participate. Each sample measures a full batch of asynchronous ops.
"""
import json
import os
import statistics
import time

import torch
import torch.distributed as dist


def measure(run, amount, reps, unit, name):
    for _ in range(4):
        run()
    torch.cuda.synchronize()
    timings = []
    for _ in range(7):
        dist.barrier()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(reps):
            run()
        torch.cuda.synchronize()
        timings.append((time.perf_counter() - start) / reps)
    seconds = statistics.median(timings)
    result = dict(name=name, unit=unit, median_us=seconds * 1e6, rate=amount / seconds)
    rows = [None] * dist.get_world_size()
    dist.all_gather_object(rows, result)
    if dist.get_rank() == 0:
        print(json.dumps(dict(name=name, unit=unit, rates=[round(r["rate"], 4) for r in rows],
                              median_us=[round(r["median_us"], 3) for r in rows])), flush=True)


def run():
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dev = torch.device('cuda', rank)
    dist.init_process_group('nccl', device_id=dev)
    if dist.get_world_size() != 8 or 'B300' not in torch.cuda.get_device_name():
        raise ValueError("Expected one eight-B300 host")
    # Bind threads near the GPUs on this node. Verify rank topology before use elsewhere.
    allowed = os.sched_getaffinity(0)
    cpus = {n for n in allowed if ((n % 96) // 48 == rank // 4)}
    if cpus:
        os.sched_setaffinity(0, cpus)
    torch.manual_seed(2026 + rank)
    torch.set_num_threads(1)
    try:
        nbytes = 1 << 30
        src = torch.empty(nbytes, device=dev, dtype=torch.uint8).random_()
        dst = torch.empty_like(src)
        measure(lambda: dst.copy_(src), 2 * nbytes / 1e12, 60, 'TB/s', 'copy_read_write')
        pinned = torch.empty(1 << 28, dtype=torch.uint8, pin_memory=True).random_()
        part = dst[:pinned.numel()]
        measure(lambda: part.copy_(pinned, non_blocking=True), pinned.numel() / 1e9, 5, 'GB/s', 'host_to_device')
        measure(lambda: pinned.copy_(part, non_blocking=True), pinned.numel() / 1e9, 5, 'GB/s', 'device_to_host')
        for m, n, k in [(5, 7168, 1536), (240, 7168, 1536), (16384, 7168, 1536),
                        (8192, 8192, 8192)]:
            x = torch.randn((m, k), device=dev, dtype=torch.bfloat16)
            w = torch.randn((n, k), device=dev, dtype=torch.bfloat16)
            y = torch.empty((m, n), device=dev, dtype=torch.bfloat16)
            measure(lambda: torch.mm(x, w.T, out=y), 2 * m * n * k / 1e12, 25,
                    'TFLOP/s', f'bf16_{m}x{n}x{k}')
        for rows in [5, 48, 240, 16384]:
            x = torch.zeros((rows, 7168), device=dev, dtype=torch.bfloat16)
            size = x.numel() * x.element_size()
            measure(lambda: dist.all_reduce(x), size * 2 * 7 / 8 / 1e9, 40, 'GB/s',
                    f'allreduce_bus_{rows}x7168')
            recv = torch.empty_like(x).flatten()
            measure(lambda: dist.all_to_all_single(recv, x.flatten()), size * 7 / 8 / 1e9, 40, 'GB/s',
                    f'alltoall_out_{rows}x7168')
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    run()
