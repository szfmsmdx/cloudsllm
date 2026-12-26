"""Offline ownership checks and optional eight-rank peer reduction tests.

  python3 tests/reduce_check.py
  make -j3 -f tests/reduce.mk
  PYTHONPATH=build/gpu torchrun --standalone --nproc-per-node=8 \
      tests/reduce_check.py --gpu --bench

Run the latter on an otherwise idle B300 node only. These are collective
microbenchmarks. They do not measure end-to-end inference latency.
"""
import argparse
import json
import os
import random
import statistics


def geometry(vectors):
    blocks = min((vectors + 255) // 256, 128)
    # Each entry counts one warp stripe, including the partial final stripe.
    seen = bytearray((vectors + 31) // 32)
    for block in range(blocks):
        for rank in range(8):
            for warp in range(8):
                start = (block + warp * blocks) * 8 + rank
                for stripe in range(start, len(seen), blocks * 64):
                    assert (stripe * 32 // 256) % blocks == block
                    assert stripe % 8 == rank
                    seen[stripe] += 1
    assert seen.count(1) == len(seen)


def ordering():
    # Randomly interleave lane publications and the two acquire barriers.
    # A sender may advance before a different rank consumes its flags, but
    # can never overwrite a generation before the destination consumed it.
    rng = random.Random(7201)
    flags = [[[0] * 8 for _ in range(8)] for _ in range(2)]
    stage = [0] * 8
    lanes = [list(range(8)) for _ in range(8)]
    while min(stage) < 256:
        ready = []
        for rank in range(8):
            n = stage[rank]
            if n == 256:
                continue
            epoch, phase = n // 2 + 1, n % 2
            incoming = flags[phase][rank]
            assert max(incoming) <= epoch
            if lanes[rank] or min(incoming) == epoch:
                ready.append(rank)
        assert ready, 'deadlock in barrier model'
        rank = rng.choice(ready)
        n = stage[rank]
        if lanes[rank]:
            dest = lanes[rank].pop(rng.randrange(len(lanes[rank])))
            assert stage[dest] > n - 2
            flags[n % 2][dest][rank] = n // 2 + 1
        else:
            stage[rank] += 1
            lanes[rank] = list(range(8))
    assert stage == [256] * 8


def cpu_checks():
    for n in (1, 31, 32, 33, 255, 256, 257, 16383, 16384, 16385, 32767, 32768, 32769,
              240 * 7168 // 8, 240 * 10752 // 4, 2048 * 7168 // 8, 2048 * 10752 // 4):
        geometry(n)
    ordering()
    print('CPU stripe ownership and 128 alternating barrier generations passed')


def cpu_rendezvous():
    import _reduce_test as native
    import torch
    import torch.distributed as dist
    rank = int(os.environ['LOCAL_RANK'])
    assert int(os.environ['RANK']) == rank and int(os.environ['WORLD_SIZE']) == 8
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    assert 'B300' in torch.cuda.get_device_name()
    dist.init_process_group('gloo')
    key = [native.unique_id() if rank == 0 else None]
    dist.broadcast_object_list(key)
    return native, native.Parallel(key[0], rank), rank


def reference(group, x):
    # Match the kernel's fixed FP32 tree. NCCL is free to choose a different
    # order or to round BF16 intermediate sums.
    values = group.gather(x).float()
    low = (values[0] + values[1]) + (values[2] + values[3])
    high = (values[4] + values[5]) + (values[6] + values[7])
    return (low + high).to(x.dtype)


def agree(torch, group, x, expected):
    checks = group.gather((x == expected).all().to(torch.int32).view(1))
    assert checks.all().item(), f'Wrong reduction on ranks {(checks == 0).nonzero().tolist()}'


def execute(peer, x):
    if not peer.run(x):
        raise RuntimeError('Unexpected fallback during custom reduction')


def correctness(torch, group, peer, rank):
    torch.manual_seed(3700 + rank)
    for dtype in (torch.bfloat16, torch.float32):
        per_vector = 8 if dtype == torch.bfloat16 else 4
        for n in (1, 15, 257, 16384, 16385, 32769, 236001):
            # Only odd ranks have unaligned storage offsets.
            storage = torch.randn(n * per_vector + 2, dtype=dtype, device='cuda')
            x = storage[rank % 2:rank % 2 + n * per_vector]
            expected = reference(group, x)
            execute(peer, x)
            agree(torch, group, x, expected)
    for dtype, n in ((torch.int32, 1), (torch.float16, 64), (torch.float32, 7),
                     (torch.bfloat16, 0), (torch.float32, (96 << 18) + 4)):
        x = torch.full((n,), 3, device='cuda', dtype=dtype)
        assert not peer.run(x) and (x == 3).all().item()
    # Graph variants share the same IPC workspace, including immediately
    # consecutive calls of different types and different CTA counts.
    variants = []
    for rows in (5, 48, 240):
        pairs = []
        for k, dtype in ((7168, torch.bfloat16), (10752, torch.float32)):
            src = torch.randn(rows, k, device='cuda', dtype=dtype)
            pairs.append((src, torch.empty_like(src)))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for src, out in pairs:
                out.copy_(src)
                execute(peer, out)
        variants.append((graph, pairs))
    for index in [2, 0, 1, 0, 0, 2, 2, 1] * 3:
        graph, pairs = variants[index]
        for src, _ in pairs:
            src.normal_()
        graph.replay()
        for src, out in pairs:
            agree(torch, group, out, reference(group, src))
        # An eager call between graph replays advances only the first CTA.
        tiny = torch.full((4,), rank + 1., device='cuda')
        execute(peer, tiny)
        agree(torch, group, tiny, torch.full_like(tiny, 36))
    for rows, cols, dtype in ((2048, 7168, torch.bfloat16), (2048, 10752, torch.float32)):
        x = torch.randn(rows, cols, dtype=dtype, device='cuda')
        expected = reference(group, x)
        execute(peer, x)
        agree(torch, group, x, expected)
    torch.cuda.synchronize()
    if not rank:
        print('8-GPU FP32 tree, BF16 output, unaligned slices, fallback and mixed graph replay passed')


def time_one(torch, group, fn, capture):
    for _ in range(4):
        fn()
    if capture:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            fn()
        fn = graph.replay
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(7):
        # Device-side barrier, outside the timed region.
        group.gather(torch.ones(1, dtype=torch.int32, device='cuda'))
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 50)
    local = torch.tensor([statistics.median(samples)], device='cuda')
    return group.gather(local).max().item()


def benchmark(torch, group, peer, rank):
    for rows in (5, 48, 240, 2048):
        for cols, dtype in ((7168, torch.bfloat16), (10752, torch.float32)):
            x = torch.zeros(rows, cols, dtype=dtype, device='cuda')
            for graph in (False, True):
                baseline = time_one(torch, group, lambda: group.reduce(x), graph)
                elapsed = time_one(torch, group, lambda: execute(peer, x), graph)
                if not rank:
                    print(json.dumps(dict(rows=rows, columns=cols, dtype=str(dtype), graph=graph,
                                          statistic='maximum rank median of seven 20-call means',
                                          nccl_us=baseline, peer_us=elapsed,
                                          speedup=baseline / elapsed)), flush=True)


def gpu_checks(bench):
    import torch
    import torch.distributed as dist
    native, group, rank = cpu_rendezvous()
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        assert native.PeerReduce.create(group, 0) is None
        assert native.PeerReduce.create(group, (1 << 20) + rank) is None
        peer = native.PeerReduce.create(group, 96 << 20)
        if peer is None:
            raise RuntimeError('This host negotiated NCCL fallback; no custom timings are valid')
        correctness(torch, group, peer, rank)
        if bench:
            benchmark(torch, group, peer, rank)
        peer.close(group)
        assert not peer.run(torch.ones(8, device='cuda'))
    del peer, group
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--bench', action='store_true')
    args = parser.parse_args()
    if args.gpu:
        gpu_checks(args.bench)
    elif args.bench:
        parser.error('--bench requires --gpu')
    else:
        cpu_checks()
