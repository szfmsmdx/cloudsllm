"""Build a bounded, zero-payload index of the pinned Kimi text tensors.

This is an offline adapter: no torch, no pickle and no checkpoint code imports.
"""
import argparse
import json
import math
from pathlib import Path
import re
import struct
import tempfile

if __package__:
    from .inspect_model import MANIFEST, read_checked
else:
    from inspect_model import MANIFEST, read_checked

WIDTH = {"U8": 1, "BF16": 2, "F32": 4}


def read_header(path):
    with path.open("rb") as fd:
        size, = struct.unpack("<Q", fd.read(8))
        if size < 2 or size > 16 << 20:
            raise ValueError(f"Invalid header size in {path.name}")
        header = json.loads(fd.read(size))
    header.pop("__metadata__", None)
    ranges = []
    for name, entry in header.items():
        shape, dtype = entry["shape"], entry["dtype"]
        if not re.fullmatch(r"[A-Za-z0-9_.]+", name) or not 1 <= len(shape) <= 4:
            raise ValueError(f"Unexpected tensor {name}")
        if any(type(d) is not int or d < 1 for d in shape):
            raise ValueError(f"Invalid shape for {name}")
        start, stop = entry["data_offsets"]
        if (type(start) is not int or type(stop) is not int or
                stop - start != math.prod(shape) * WIDTH[dtype]):
            raise ValueError(f"Length mismatch for {name}")
        ranges.append((start, stop, name, dtype, shape))
    end = 0
    for start, stop, name, dtype, shape in sorted(ranges):
        if start != end:
            raise ValueError(f"Unexpected gap or overlap at {name}")
        end = stop
        yield name, dtype, shape, start + 8 + size, stop - start
    if end + size + 8 != path.stat().st_size:
        raise ValueError(f"Truncated or oversized shard {path.name}")


def build(model, out):
    digests = {p: h for h, p in (s.split() for s in MANIFEST.read_text().splitlines())}
    index = "model.safetensors.index.json"
    data = read_checked(model / index, digests["model/" + index])
    names = {k: v for k, v in data["weight_map"].items() if k.startswith("language_model.")}
    count = total = 0
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        temp = Path(tmp) / "index"
        with temp.open("w", encoding="ascii") as f:
            for shard in sorted(set(names.values())):
                if not re.fullmatch(r"model-[0-9]{5}-of-000096.safetensors", shard):
                    raise ValueError("Unexpected shard name")
                for key, dtype, shape, offset, length in read_header(model / shard):
                    if names.pop(key, None) != shard:
                        raise ValueError(f"Unexpected tensor {key}")
                    print(shard, key.removeprefix("language_model."), dtype, offset, length,
                          *shape, file=f)
                    count += 1
                    total += length
        if names or count != 497172:
            raise ValueError("Incomplete Kimi text checkpoint")
        temp.replace(out)
    print(f"Indexed {count} text tensors, {total} bytes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    ap.add_argument("out", type=Path)
    opts = ap.parse_args()
    build(opts.model, opts.out)
