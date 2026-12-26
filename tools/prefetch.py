"""Best-effort Linux page-cache warmup for verified local checkpoint shards."""
import argparse
import concurrent.futures
import ctypes as ct
import mmap
import os
from pathlib import Path
import time


def prefetch(path):
    libc = ct.CDLL(None, use_errno=True)
    page = mmap.PAGESIZE
    with path.open("rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_COPY) as view:
        resident = bytearray((len(view)+page-1)//page)
        address = ct.addressof(ct.c_char.from_buffer(view))
        if libc.mincore(ct.c_void_p(address), ct.c_size_t(len(view)),
                        (ct.c_uint8 * len(resident)).from_buffer(resident)):
            err = ct.get_errno()
            raise OSError(err, os.strerror(err))
        chunk = (8 << 20)//page
        for start in range(0, len(resident), chunk):
            if resident[start:start+chunk].count(0):
                os.posix_fadvise(source.fileno(), start*page, chunk*page, os.POSIX_FADV_WILLNEED)
    return resident.count(0)*page


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    files = sorted(args.model.glob("model-*-of-000096.safetensors"))
    if len(files) != 96:
        ap.error("Expected the 96 main model shards")
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        count = sum(pool.map(prefetch, files))
    print(f"Nonresident before hints: {count} bytes. Elapsed: {time.monotonic()-start:.3f} s")
