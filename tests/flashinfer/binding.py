"""Minimal ctypes driver for the standalone C++ backend. No server imports."""
import ctypes as C
from pathlib import Path

MOE = "fused_moe_trtllm_sm100.so"
QUANT = "mxfp8_quantization_sm100.so"


class Run(C.Structure):
    _fields_ = (
        [(k, C.c_void_p) for k in ["stream", "arena"]]
        + [(k, C.c_size_t) for k in ["capacity", "used"]]
        + [(k, C.c_int) for k in "device tokens ep precision route deferred tile tactic enable_pdl".split()]
        + [(k, C.c_void_p) for k in "ids mix x xq xs w13 s13 w2 s2 alpha beta out partials permutation".split()]
        + [("rows", C.c_int64)]
    )


def check_signature(function):
    function.argtypes = []
    function.restype = C.c_uint64
    expected = (0x07200002 << 32) | C.sizeof(Run)
    if function() != expected:
        raise RuntimeError("Rebuild FI bridge and adapter from the same source version")


def check(error):
    if error:
        raise RuntimeError(error.decode(errors="replace"))


class Bridge:
    def __init__(self, directory, moe, cubins, quant=None):
        self.lib = C.CDLL(str(Path(directory).resolve() / "bridge.so"), mode=C.RTLD_GLOBAL)
        check_signature(self.lib.fi_bridge_signature)
        self.lib.fi_open.argtypes = [C.c_char_p] * 3
        self.lib.fi_run.argtypes = [C.POINTER(Run)]
        self.lib.fi_configs.argtypes = [C.c_int, C.c_int, C.POINTER(C.c_int), C.c_int, C.POINTER(C.c_int)]
        for method in (self.lib.fi_open, self.lib.fi_run, self.lib.fi_configs):
            method.restype = C.c_char_p
        check(self.lib.fi_open(*(str(Path(path).resolve()).encode() if path else None
                                for path in [moe, cubins, quant])))

    def __call__(self, args):
        check(self.lib.fi_run(C.byref(args)))

    def configs(self, tokens, precision):
        n = C.c_int()
        check(self.lib.fi_configs(tokens, precision, None, 0, C.byref(n)))
        capacity = n.value
        if not 0 < capacity < (1 << 20):
            raise RuntimeError(f"Unexpected tactic count {capacity}")
        raw = (C.c_int * (capacity * 2))()
        check(self.lib.fi_configs(tokens, precision, raw, capacity, C.byref(n)))
        if n.value > capacity:
            raise RuntimeError(f"{n.value} tactics exceed {capacity} slots")
        return list(zip(raw[0:n.value*2:2], raw[1:n.value*2:2]))
