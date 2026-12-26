"""Bitwise checks of pinned host paging, including all 24 sparse layers.

python3 tests/stage_check.py --library build/gpu/_cloudsllm.so
"""
import argparse
import ctypes as ct
from pathlib import Path
import statistics
import torch


def run(lib, frames, count):
    torch.manual_seed(777)
    page_bytes = 8 * (576 + 256) * 24
    # cudaHostAlloc allocations have a single UVA address on this node.
    host = torch.full((count, page_bytes), 0, dtype=torch.uint8, pin_memory=True)
    rows = frames * 8
    values = torch.randint(256, (24, frames, 8, 576), device="cuda", dtype=torch.uint8)
    keys = torch.randint(256, (24, frames, 8, 256), device="cuda", dtype=torch.uint8)
    order = torch.randperm(count)
    before = torch.randperm(frames)[:count]
    after = torch.randperm(frames)[:count]
    orig_v, orig_k = values[:, before], keys[:, before]

    def operations(frames):
        table = torch.stack([host.data_ptr() + order*page_bytes, frames.long()], 1)
        return table.cuda()

    src, dst = operations(before), operations(after)

    def transfer(mapping, restore):
        assert not lib(values.data_ptr(), keys.data_ptr(), rows, 24, mapping.data_ptr(),
                       count, restore, torch.cuda.current_stream().cuda_stream)

    transfer(src, False)
    values.zero_()
    keys.zero_()
    transfer(dst, True)
    torch.cuda.synchronize()
    torch.testing.assert_close(values[:, after], orig_v, atol=0, rtol=0)
    torch.testing.assert_close(keys[:, after], orig_k, atol=0, rtol=0)
    expected = torch.cat((orig_v.flatten(2), orig_k.flatten(2)), 2).transpose(0, 1).flatten(1)
    torch.testing.assert_close(host[order], expected.cpu(), atol=0, rtol=0)
    assert values.count_nonzero() == orig_v.count_nonzero()
    assert keys.count_nonzero() == orig_k.count_nonzero()
    for restore in (False, True):
        events = [torch.cuda.Event(enable_timing=True) for _ in range(10)]
        for start in events:
            start.record()
            transfer(dst, restore)
        torch.cuda.synchronize()
        dt = statistics.median(a.elapsed_time(b) for a, b in zip(events, events[1:]))
        print(f"pages={count} load={restore} ms={dt:.4f} GB_s={page_bytes*count/dt/1e6:.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, required=True)
    op = ct.CDLL(str(p.parse_args().library.resolve())).cloudsllm_stage
    op.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p,
                   ct.c_int, ct.c_bool, ct.c_void_p]
    op.restype = ct.c_int
    for n, count in ((7, 1), (256, 239), (2048, 2048)):
        run(op, n, count)
