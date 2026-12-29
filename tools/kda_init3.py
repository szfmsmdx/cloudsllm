"""Cold-start FlashInfer KDA for the optional native KDA3=2 path.

Call initialize(extension_path) in each TP rank after set_device, before
starting the model. Only the handoff of the captured graph is Python; no
Python operations run during model forwarding. One process per GPU.
"""
import ctypes as C
import os
from pathlib import Path

import torch

_owners = {}


class _Buffers(C.Structure):
    _fields_ = [(name, C.c_void_p) for name in
                ("qkv", "forget", "beta", "a_log", "dt_bias", "memory", "out")]


def _capture(steps, device, stream, io):
    from flashinfer.kda import RecurrentKDAPrefillWrapper

    def zeros(*shape, dtype=torch.bfloat16):
        return torch.zeros(shape, dtype=dtype, device=device)

    cu = torch.tensor([0, steps], device=device, dtype=torch.int64)
    index = zeros(1, dtype=torch.int32)
    # Re-slice the flat user buffers for each length so there is no gap
    # between the Q/K/V planes. Shared base pointer = shared native event.
    if io is None:
        qkv = zeros(3, 1, steps, 12, 128)
        forget = zeros(1, steps, 12, 128)
        beta = zeros(1, steps, 12)
        out = torch.empty_like(forget)
    else:
        n = steps * 1536
        slab = io[:5*n + steps*12].zero_()
        qkv = slab[:3*n].view(3, 1, steps, 12, 128)
        forget = slab[3*n:4*n].view(1, steps, 12, 128)
        out = slab[4*n:5*n].view_as(forget)
        beta = slab[5*n:].view(1, steps, 12)
    decay = zeros(12, dtype=torch.float32)
    bias = zeros(1536, dtype=torch.float32)
    memory = zeros(1, 12, 128, 128, dtype=torch.float32)
    wrapper = RecurrentKDAPrefillWrapper(device)
    wrapper.plan(cu)
    kwargs = dict(q=qkv[0], k=qkv[1], v=qkv[2], g=forget, beta=beta,
                  A_log=decay, dt_bias=bias, initial_state=memory, ssm_state_indices=index,
                  output_final_state=False, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                  lower_bound=-5., beta_is_logit=True, output=out)
    if wrapper.run(**kwargs)[0].data_ptr() != out.data_ptr():
        raise RuntimeError("KDA3 FlashInfer did not write the supplied output")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = wrapper.run(**kwargs)[0]
    if result.data_ptr() != out.data_ptr():
        raise RuntimeError("KDA3 capture did not preserve the output address")
    graph.replay()
    stream.synchronize()
    buffers = _Buffers(*(v.data_ptr() for v in (qkv, forget, beta, decay, bias, memory, out)))
    return graph, buffers, qkv, kwargs, wrapper, cu


@torch.no_grad()
def initialize(library_path):
    """Register the FI plans before creating model layers (one process per rank)."""
    dev = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(dev) != (10, 3):
        raise RuntimeError("KDA3 requires B300 SM103")
    path = str(Path(library_path).resolve())
    lib = C.CDLL(path)
    register = lib.cloudsllm_kda3_register
    register.argtypes = [C.c_int, C.c_void_p, _Buffers]
    register.restype = C.c_int
    wide = os.environ.get("CLOUDSLLM_WIDE4") == "1"
    lengths = (2048, 4096, 8192, 16384) if wide else (2048, 4096)
    pending = [n for n in lengths if (path, dev.index, n) not in _owners]
    if not pending:
        return
    before = torch.cuda.memory_allocated(dev)
    stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(stream):
        # Only the explicit input/output storage is shared. Each shape keeps
        # a separate planner, private graph allocations and FP32 state staging.
        io = (torch.empty(max(pending)*(5*1536+12), device=dev, dtype=torch.bfloat16)
              if wide else None)
        for steps in pending:
            key = (path, dev.index, steps)
            plan = _capture(steps, dev, stream, io)
            graph, buffers = plan[:2]
            # Retain everything before passing references to the native runtime.
            handle = graph.raw_cuda_graph_exec()
            _owners[key] = plan, stream, lib, io
            rc = register(steps, handle, buffers)
            if rc:
                del _owners[key]
                raise RuntimeError(f"KDA3 register: cudaError_t {rc}")
            print(f"KDA3 FlashInfer registered device={dev} steps={steps}", flush=True)
    if wide:
        used = torch.cuda.memory_allocated(dev) - before
        print(f"KDA3 wide device={dev} io_bytes={io.nbytes} torch_alloc_delta={used}", flush=True)
