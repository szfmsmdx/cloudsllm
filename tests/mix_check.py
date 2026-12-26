"""AttnRes kernel comparison. Run separately from the serving process."""
import argparse
import ctypes as ct
import os
from pathlib import Path
from statistics import median

import torch

WIDTH = 7168
P = ct.c_void_p


class Mix(ct.Structure):
    _fields_ = [('residual', P*9), ('count', ct.c_int), ('query', P),
                ('gamma', P), ('mixed', P), ('normalized', P)]


def descriptor(x, query, gamma, mixed, normalized):
    assert 1 <= len(x) <= 9 and x.shape[2] == WIDTH
    return Mix((P*9)(*(a.data_ptr() for a in x)), len(x), query.data_ptr(),
               gamma.data_ptr(), mixed.data_ptr() if mixed is not None else None,
               normalized.data_ptr())


def reference(x, q, gamma):
    """Independent high-precision implementation for the CPU sanity check."""
    x = x.double()
    scale = torch.rsqrt((x*x).mean(-1)+1.e-5)
    scores = torch.einsum('bnh,h->bn', x, q.double())*scale
    coeff = torch.softmax(scores, 0)
    mix = torch.einsum('bn,bnh->nh', coeff, x).bfloat16()
    y = mix.double()*torch.rsqrt(mix.double().square().mean(-1, keepdim=True)+1.e-5)
    return mix, (y*gamma.double()).bfloat16()


def cpu_check():
    torch.manual_seed(115)
    g = torch.rand(WIDTH).bfloat16()
    q = torch.zeros(WIDTH)
    for k in range(1,10):
        # Multiples of k give an exactly representable mean for every k.
        x = (torch.randint(1, 9, (k, 3, WIDTH))*k).bfloat16()
        mixed, y = reference(x, q, g)
        assert torch.equal(mixed, x.float().mean(0).bfloat16())
        assert torch.isfinite(y).all()
        desc = descriptor(x, q, g, None, y)
        assert desc.count == k and desc.mixed is None
        assert all(desc.residual[i] == x[i].data_ptr() for i in range(k))
        # Packing must conserve the FMA order (two consecutive 512-wide strips).
        columns = torch.arange(WIDTH).view(7, 2, 512).permute(2, 0, 1)
        assert torch.equal(columns.reshape(512, 14), torch.arange(WIDTH).view(14, 512).T)
    print("CPU descriptor, uniform mixing and packed column order passed")


def one(lib, rows, count, tap, pattern, repeat):
    device = "cuda"
    args = dict(device=device, dtype=torch.bfloat16)
    x = torch.randn(count, rows, WIDTH, **args)
    q = torch.randn(WIDTH, device=device).div_(WIDTH**.5)
    gamma = torch.randn(WIDTH, **args)
    if pattern == "zero":
        x.zero_()
    if pattern == "peaked":
        q.mul_(80.)
        x[0].mul_(.01)
    if pattern == "equal":
        x[1:].copy_(x[:1].expand_as(x[1:]))
    stream = torch.cuda.current_stream()
    outputs = []
    graphs = []

    for mode in (False, True):
        mixed = torch.full_like(x[0], torch.nan) if tap else None
        y = torch.full_like(x[0], torch.nan)
        a = descriptor(x,q,gamma,mixed,y)
        def launch():
            rc = lib.cloudsllm_test_mix(a, rows, mode, stream.cuda_stream)
            if rc:
                raise RuntimeError(f"mix kernel CUDA error {rc}")
        launch()
        outputs.append((y, mixed))
        if repeat:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                launch()
            graphs.append(graph)
            graph.replay()
    for lhs, rhs in zip(*outputs):
        if lhs is None:
            continue
        assert torch.isfinite(lhs).all()
        torch.testing.assert_close(lhs.view(torch.int16), rhs.view(torch.int16), rtol=0, atol=0)
    if not repeat:
        return
    times = [[], []]
    for i in range(repeat):
        for j in (i%2, (i+1)%2):
            a,b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            for _ in range(20):
                graphs[j].replay()
            b.record()
            b.synchronize()
            times[j].append(a.elapsed_time(b)*50)
    base, alt = map(median, times)
    print(f"rows={rows} blocks={count} tap={tap} exact=1 ref_us={base:.3f} "
          f"cached_us={alt:.3f} speedup={base/alt:.3f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("library", nargs="?", type=Path)
    p.add_argument("--bench",action="store_true")
    p.add_argument("--repeat",type=int,default=7)
    a=p.parse_args()
    if os.environ.get("CLOUDSLLM_CACHE_RESIDUAL", "0") != "0":
        p.error("Unset CLOUDSLLM_CACHE_RESIDUAL so the reference is independent")
    torch.set_num_threads(2)
    cpu_check()
    if not a.library:
        if a.bench:
            p.error("Benchmark needs a compiled library")
        return
    lib=ct.CDLL(str(a.library.resolve()))
    lib.cloudsllm_test_mix.argtypes=[Mix,ct.c_int,ct.c_bool,P]
    lib.cloudsllm_test_mix.restype=ct.c_int
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(6721)
        for pattern in ("zero","peaked","equal","normal"):
            for k in range(1,10):
                for tap in (False, True):
                    one(lib,17,k,tap,pattern,0)
        torch.cuda.synchronize()
        print("72 bitwise CUDA checks passed")
        if a.bench:
            for rows in (5, 240, 1024, 4096):
                for k in range(2,10):
                    one(lib,rows,k,False,"normal",a.repeat)


if __name__ == "__main__":
    main()
