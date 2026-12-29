"""Bit-exact MLA4 pack regression. Single GPU. No FI Python, model, or SG."""
import ctypes as ct
import json
import os
from pathlib import Path
from statistics import median

import torch

P = ct.c_void_p
I = ct.c_int
BF = torch.bfloat16
F8 = torch.float8_e4m3fn


def bench(fn):
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times = []
    for _ in range(11):
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(1000 * start.elapsed_time(end))
    return round(median(times[3:]), 3)


def check(pack, n):
    stream = torch.cuda.current_stream().cuda_stream
    args = {"device": "cuda", "dtype": BF}
    torch.cuda.manual_seed(7000+n)
    # Exactly the producer strides in Retriever: bmm [96,n,512] followed
    # by a transpose view, and mm output [n,96,192] with a 64-wide tail.
    nope = torch.randn(96, n, 512, **args)
    full = torch.randn(n, 96, 192, **args)
    storage = torch.empty(n*128*576+512, device="cuda", dtype=torch.uint8)
    out = storage[256:-256].view(n, 128, 576)
    padded = torch.empty_like(out)

    def reference():
        q = torch.cat((nope.transpose(0, 1), full[:, :, 128:]), dim=2)
        padded.zero_().view(F8)[:, :96].copy_(q.clamp(-448., 448.))

    def fused():
        rc = pack(nope.data_ptr(), full.data_ptr(), out.data_ptr(), n, stream)
        if rc:
            raise RuntimeError(("cloudsllm_mla4_pack", rc))

    def compare():
        storage.fill_(173)
        reference()
        fused()
        assert (storage[:256] == 173).all() and (storage[-256:] == 173).all()
        count = (out != padded).sum().item()
        if count:
            i = (out != padded).nonzero()[0].tolist()
            raise AssertionError((n, count, i, out[tuple(i)].item(), padded[tuple(i)].item()))
        assert not out[:, 96:].any()

    assert pack(nope.data_ptr(), full.data_ptr(), out.data_ptr(), 512, stream) == 1
    assert pack(nope.data_ptr(), full.data_ptr(), out.data_ptr()+1, n, stream) == 1
    compare()
    old_us = bench(reference)
    pack_us = bench(fused)
    # Every finite BF16 encoding, signed zero, subnormals, rounding ties,
    # and both infinities. NaNs are invalid model inputs and have no unique
    # canonical encoding. Place the patterns in both sides of the Q boundary.
    bits = torch.arange(65536, device="cuda", dtype=torch.int32).short().view(BF)
    bits.masked_fill_(bits.isnan(), 0.)
    nope.view(-1)[:65536].copy_(bits)
    full.view(-1, 192)[:1024, 128:].copy_(bits.view(1024, 64))
    compare()
    print("mla4_pack", json.dumps(dict(device=torch.cuda.current_device(), t=n*8, n=n, bytes_per_call=out.numel(),
          byte_mismatch=0, non_nan_bf16_patterns=65282, old_us=old_us,
          pack_us=pack_us, speedup=round(old_us/pack_us, 3),
          saved_24_ms=round(24*(old_us-pack_us)/1000, 4))), flush=True)


@torch.inference_mode()
def main():
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    ct.CDLL("libcuda.so.1", mode=ct.RTLD_GLOBAL)
    lib = ct.CDLL(str(Path(os.environ["CLOUDSLLM_FI_LIB"]) / "_cloudsllm.so"))
    pack = lib.cloudsllm_mla4_pack
    pack.argtypes = [P, P, P, I, P]
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in (1024, 2048):
            check(pack, n)
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
