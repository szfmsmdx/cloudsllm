"""No weights: torchrun --standalone --nproc-per-node=8 tests/pipe6_check.py BUILD_DIR."""
import argparse
import ctypes as C
import os
from pathlib import Path
import subprocess
import tempfile

import torch
import torch.distributed as dist
from torch._C._distributed_c10d import _SymmetricMemory

P, I = C.c_void_p, C.c_int
BF, H = torch.bfloat16, 7168
BASE, FLAGS, ARENA = (n << 19 for n in (336, 560, 562))


def link(folder, rank):
    cuda = Path(os.getenv("CUDA_HOME", "/usr/local/cuda"))
    with tempfile.TemporaryDirectory() as temp:
        path = [str(Path(temp) / "trial.so")]
        if not rank:
            subprocess.run(["g++", "-std=c++20", "-O3", "-fPIC", "-shared", "-Iinclude", "-Isrc",
                            "-I"+str(cuda/"include"), "tests/pipe6_driver.cpp",
                            str(folder/"reduce4.o"), str(folder/"mix3.o"), "-L"+str(cuda/"lib64"),
                            "-lcudart", "-o", path[0]], check=True)
        dist.broadcast_object_list(path, src=0)
        api = C.CDLL(path[0])
        dist.barrier()
    api.pipe_create.argtypes = api.pipe_free.argtypes = [P]
    api.pipe_trial.argtypes = [P]*3 + [I]*4 + [P]*7
    return api


def check(fn, *args):
    rc = fn(*args)
    if rc:
        raise RuntimeError(f"{fn.__name__} returned CUDA status {rc}")


def exact(a, b):
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))


def exercise(api, owner, rank, buf, handle, rows, pulls):
    stream = torch.cuda.current_stream()
    n = rows*H
    x = buf[:n].view(rows, H)
    live = buf[BASE:BASE+n].view_as(x)
    guards = [a for a in (buf[n:BASE], buf[BASE+n:FLAGS]) if a.numel()]
    for a in guards:
        a.fill_(89.)
    torch.cuda.manual_seed(rows)
    previous = torch.randn_like(live)
    live.copy_(previous)
    history = torch.randn(8, rows, H, device="cuda", dtype=BF)
    q = torch.randn(H, device="cuda") / H**.5
    gamma = torch.randn(H, device="cuda", dtype=BF)
    out, updated = torch.empty_like(x), torch.empty_like(x)
    torch.cuda.manual_seed(rows+rank+1)

    def launch(enable, expected):
        selected = I(-1)
        check(api.pipe_trial, owner, buf.data_ptr(), handle.multicast_ptr, rows, rank,
              enable, k, inputs, q.data_ptr(), gamma.data_ptr(), out.data_ptr(),
              updated.data_ptr(), stream.cuda_stream, C.byref(selected))
        assert selected.value == expected, (enable, expected, selected.value)

    def reset():
        x.copy_(src)
        updated.fill_(float("nan"))
        out.fill_(float("nan"))

    def verify():
        for t, ref in zip((x, updated, out), gold):
            exact(t, ref)
        exact(live, previous)

    for k in range(2, 10):
        inputs = (P*k)(*(a.data_ptr() for a in history[:k-1]), live.data_ptr())
        src = torch.randn_like(x)
        src[:, 0] = rank+1
        reset()
        launch(False, False)
        pulls += 1
        assert bool((x[:, 0] == 36.).all()) and bool(torch.isfinite(out).all())
        exact(updated, previous+x)
        gold = [t.clone() for t in (x, updated, out)]
        # Capture both before and after the first eager allocation. The
        # captured serial path uses exactly one pair of rendezvous gates.
        if k in (2, 9):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                launch(True, False)
            dist.barrier()
            reset()
            graph.replay()
            pulls += 1
            verify()
        reset()
        if rank == k%8:
            torch.cuda._sleep(1200000)
        launch(True, True)
        pulls += rows//4096
        verify()
    torch.cuda.synchronize()
    dist.barrier()
    # No other signal words, including the FFN gates, may change.
    signals = buf[FLAGS:].view(torch.int32)
    expected = torch.zeros_like(signals)
    offset = (64 << 10)//4
    expected[offset:offset+7*32:32] = 16*pulls
    expected[offset+14*32:offset+14*32+7] = 16*pulls
    assert torch.equal(signals, expected)
    for a in guards:
        assert bool((a == 89.).all())
    dist.barrier()
    if not rank:
        print("pipe6 passed", rows, "rows, K=2..9, eager and graph fallback", flush=True)
    return pulls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo")
    assert dist.get_world_size() == 8 and dist.get_rank() == rank
    api = link(args.build, rank)
    with torch.cuda.stream(torch.cuda.Stream()):
        owner = P()
        check(api.pipe_create, C.byref(owner))
        device = torch.device("cuda", rank)
        buf = _SymmetricMemory.empty_strided_p2p((ARENA,), [1], BF, device, dist.group.WORLD.group_name)
        handle = _SymmetricMemory.rendezvous(buf)
        assert handle and handle.multicast_ptr and handle.world_size == 8
        buf[FLAGS:].zero_()
        torch.cuda.synchronize()
        dist.barrier()
        pulls = 0
        for rows in (8192, 16384):
            pulls = exercise(api, owner, rank, buf, handle, rows, pulls)
        check(api.pipe_free, owner)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
