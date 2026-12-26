"""Exercise CPU ABI, allocation, callback and failures via official TVM FFI."""
import ctypes as C
from pathlib import Path
import sys
import tempfile

from binding import Bridge, Run

build = Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory() as tmp:
    payload = Path(tmp) / "payload"
    payload.write_bytes(b"abc")
    b = Bridge(build, build / "mock.so", tmp, build / "mock.so")
    assert b.configs(5, 1) == [(16, 22), (32, 11)]
    buf = C.create_string_buffer(2**20 + 256)
    ptr = (C.addressof(buf) + 255) & -256
    a = Run(stream=42, arena=ptr, capacity=2**20, tokens=5, tile=-1, tactic=-1)
    for key in "ids mix x xq xs w13 s13 w2 s2 alpha beta out".split():
        setattr(a, key, ptr)
    for a.precision in (0, 1, 2):
        for a.deferred in (0, 1):
            for a.ep in (0, 1):
                for a.route in (0, 1, 2):
                    b(a)
                    assert a.used == 32*3584*2 + 512
                    if a.deferred:
                        assert a.rows == 32 and a.partials == ptr and a.permutation == ptr + 32*3584*2
                    else:
                        assert not a.partials and not a.permutation
    for content, capacity, expected in [(b"bad", 2**20, "hash mismatch"), (b"abc", 64, "workspace exhausted")]:
        payload.write_bytes(content)
        a.capacity = capacity
        try:
            b(a)
        except RuntimeError as e:
            assert expected in str(e), str(e)
        else:
            raise AssertionError(expected)
    a.capacity = 2**20
    b(a)
    with tempfile.TemporaryDirectory() as other:
        outside = Path(other) / "outside"
        outside.write_bytes(b"abc")
        payload.unlink()
        payload.symlink_to(outside)
        try:
            b(a)
        except RuntimeError as e:
            assert "outside package" in str(e), str(e)
        else:
            raise AssertionError("link outside approved cubin root")
print("CPU mock passed 36 ABI cases, tactic query, cubin integrity, path containment and workspace recovery")
