"""Kimi K3.1 Pro KDA, one tensor-parallel shard.

The linear projections use PyTorch. The default CUDA path uses our standalone
kernel. The independent PyTorch recurrence is for short numerical tests only.
The caller owns the input RMSNorm, TP sum and stream ordering.
"""

import ctypes as ct
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F


D = 128
HEADS = 96
HIDDEN = 7168
BF = torch.bfloat16
FP = torch.float32


class Projected(NamedTuple):
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    f: torch.Tensor
    g: torch.Tensor
    b: torch.Tensor


class Parameters(NamedTuple):
    conv: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    norm: torch.Tensor


@dataclass
class State:
    memory: torch.Tensor
    history: torch.Tensor

    @classmethod
    def zeros(cls, batch, heads, device):
        return cls(torch.zeros(batch, heads, D, D, device=device, dtype=FP),
                   torch.zeros(batch, 3, 3, heads, D, device=device, dtype=BF))

    def clone(self):
        return State(self.memory.clone(), self.history.clone())


def _check(tensor, shape, dtype, device):
    if (tuple(tensor.shape) != tuple(shape) or tensor.dtype != dtype or tensor.device != device
            or not tensor.is_contiguous()):
        raise ValueError(f"Expected contiguous {shape} {dtype} on {device}, "
                         f"got {tuple(tensor.shape)} {tensor.dtype} on {tensor.device}")


def _validate(x, p, state, slots=None):
    batch, steps, heads, dim = x.q.shape
    if not (batch >= 1 and steps >= 1 and 1 <= heads <= HEADS and dim == D):
        raise ValueError("Expected nonempty [B,T,H,128] projections")
    device = x.q.device
    for item in x[:5]:
        _check(item, (batch, steps, heads, D), BF, device)
    _check(x.b, (batch, steps, heads), BF, device)
    _check(p.conv, (3, heads, D, 4), FP, device)
    _check(p.a_log, (heads,), FP, device)
    _check(p.dt_bias, (heads, D), FP, device)
    _check(p.norm, (D,), FP, device)
    capacity = batch
    if slots is not None:
        _check(slots, (batch,), torch.int32, device)
        capacity = state.memory.shape[0]
        ordered = slots.sort().values
        torch._assert_async(((ordered[1:] > ordered[:-1]).all() & (ordered[0] >= 0)
                             & (ordered[-1] < capacity)), "Invalid or duplicate KDA slots")
    _check(state.memory, (capacity, heads, D, D), FP, device)
    _check(state.history, (capacity, 3, 3, heads, D), BF, device)
    return batch, steps, heads


def _convolve(x, p, state):
    # [B,QKV,T+3,H,D]. Weight index 0 applies to the oldest input.
    raw = torch.cat((state.history, torch.stack(x[:3], dim=1)), dim=2)
    taps = raw.unfold(2, 4, 1)
    conv = (taps.float() * p.conv[None, :, None]).sum(dim=-1)
    return F.silu(conv).to(BF).unbind(dim=1), raw[:, :, -3:]


def _gated_output(y, x, p):
    z = y.float()
    z = z * torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + 1e-5)
    return (z * p.norm * torch.sigmoid(x.g.float())).to(BF)


@torch.no_grad()
def reference(x, p, state):
    """Eager FP32 recurrence with BF16 convolution/output boundaries. Updates state."""
    _, steps, _ = _validate(x, p, state)
    (q, k, v), history = _convolve(x, p, state)
    q, k, v = q.float(), k.float(), v.float()
    q = q * torch.rsqrt(q.square().sum(dim=-1, keepdim=True) + 1e-6) * (D ** -0.5)
    k = k * torch.rsqrt(k.square().sum(dim=-1, keepdim=True) + 1e-6)
    decay = torch.exp(-5 * torch.sigmoid((x.f.float() + p.dt_bias) * p.a_log.exp()[:, None]))
    beta = torch.sigmoid(x.b.float())
    ys = []
    s = state.memory
    for t in range(steps):
        s = s * decay[:, t, :, None, :]
        prediction = (s * k[:, t, :, None, :]).sum(dim=-1)
        update = beta[:, t, :, None] * (v[:, t] - prediction)
        s = s + update[..., None] * k[:, t, :, None, :]
        ys.append((s * q[:, t, :, None, :]).sum(dim=-1))
    state.memory.copy_(s)
    state.history.copy_(history)
    return _gated_output(torch.stack(ys, dim=1).to(BF), x, p)


@torch.no_grad()
def chunk_reference(x, p, state):
    """FP32 algebraic check of the 16-token factorization in kda_prefill.cu."""
    _, steps, _ = _validate(x, p, state)
    (q, k, v), history = _convolve(x, p, state)
    q, k, v = (item.transpose(1, 2).float() for item in (q, k, v))
    q *= (q.square().sum(-1, keepdim=True) + 1e-6).rsqrt() / (D ** .5)
    k *= (k.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
    g = -5 * torch.sigmoid((x.f.float() + p.dt_bias) * p.a_log.exp()[:, None])
    beta = torch.sigmoid(x.b.float()).transpose(1, 2).unsqueeze(-1)
    s = state.memory.transpose(-1, -2)
    ys = []
    for start in range(0, steps, 16):
        block = slice(start, start + 16)
        d = g[:, block].transpose(1, 2).cumsum(2).exp()
        z, a = q[:, :, block] * d, k[:, :, block] * d
        inverse = k[:, :, block] / d
        coupling = (a @ inverse.transpose(-1, -2)).tril(-1)
        causal = (z @ inverse.transpose(-1, -2)).tril()
        scale = beta[:, :, block]
        rhs = scale * (v[:, :, block] - a @ s)
        delta = torch.linalg.solve_triangular(coupling * scale, rhs, upper=False, unitriangular=True)
        ys.append(z @ s + causal @ delta)
        end = d[:, :, -1:]
        s = s * end.transpose(-1, -2) + (inverse * end).transpose(-1, -2) @ delta
    state.memory.copy_(s.transpose(-1, -2))
    state.history.copy_(history)
    return _gated_output(torch.cat(ys, dim=2).transpose(1, 2).to(BF), x, p)


class _Arguments(ct.Structure):
    _fields_ = ([(name, ct.c_void_p) for name in Projected._fields + Parameters._fields +
                 ("state", "history", "output", "journal")] +
                [(name, ct.c_int) for name in ("batch", "steps", "heads")] + [("slots", ct.c_void_p)])


def _status(code):
    if code:
        raise RuntimeError(f"KDA CUDA launch failed with cudaError_t {code}")


class Pending:
    """Retain only the raw QKV and O(T*H*D) update journal per speculative block."""
    def __init__(self, lib, x, state, journal, stream, slots):
        self.lib, self.qkv, self.state = lib, x[:3], state
        self.journal, self.stream = journal, stream
        self.slots = slots

    def commit(self, keep):
        """keep counts committed input slots. A zero row is a complete rollback."""
        if self.journal is None:
            raise RuntimeError("KDA block already committed")
        batch, steps, heads = self.journal.shape[:3]
        device = self.journal.device
        _check(keep, (batch,), torch.int32, device)
        with torch.cuda.device(device):
            if torch.cuda.current_stream() != self.stream:
                raise RuntimeError("KDA commit must use the verification stream")
            args = _Arguments(*(t.data_ptr() for t in self.qkv),
                              state=self.state.memory.data_ptr(), history=self.state.history.data_ptr(),
                              journal=self.journal.data_ptr(), batch=batch, steps=steps, heads=heads,
                              slots=self.slots.data_ptr() if self.slots is not None else None)
            invalid = torch.zeros((), device=device, dtype=torch.int32)
            _status(self.lib.cloudsllm_kda_commit(args, keep.data_ptr(), invalid.data_ptr(),
                                                  self.stream.cuda_stream))
            self.qkv = self.journal = None
            torch._assert_async(invalid == 0, "Invalid KDA accepted prefix length")


class Cuda:
    def __init__(self, library):
        self.lib = ct.CDLL(str(Path(library).resolve()))
        self.lib.cloudsllm_kda_forward.argtypes = [_Arguments, ct.c_void_p]
        self.lib.cloudsllm_kda_commit.argtypes = [_Arguments, ct.c_void_p, ct.c_void_p, ct.c_void_p]
        if hasattr(self.lib, "cloudsllm_kda_prefill"):
            self.lib.cloudsllm_kda_workspace.argtypes = [ct.c_int, ct.c_int, ct.c_int]
            self.lib.cloudsllm_kda_workspace.restype = ct.c_size_t
            self.lib.cloudsllm_kda_prefill.argtypes = [_Arguments, ct.c_void_p, ct.c_size_t,
                                                      ct.c_void_p]

    def prefill(self, x, p, state, slots=None, workspace=None):
        """Optional 16-token BF16 MMA prefill. Verification still uses forward()."""
        batch, steps, heads = _validate(x, p, state, slots)
        if not x.q.is_cuda:
            raise ValueError("Expected CUDA projections")
        n = self.lib.cloudsllm_kda_workspace(batch, steps, heads)
        if not n:
            raise ValueError("Unsupported prefill shape")
        if workspace is None:
            workspace = torch.empty(n, device=x.q.device, dtype=torch.uint8)
        if (workspace.dtype != torch.uint8 or not workspace.is_contiguous()
                or workspace.device != x.q.device or workspace.numel() < n):
            raise ValueError("Invalid KDA prefill workspace")
        with torch.cuda.device(x.q.device):
            stream = torch.cuda.current_stream()
            out = torch.empty_like(x.q)
            args = _Arguments(*(t.data_ptr() for t in (*x, *p, state.memory, state.history, out)),
                              None, batch, steps, heads, slots.data_ptr() if slots is not None else None)
            _status(self.lib.cloudsllm_kda_prefill(args, workspace.data_ptr(), n, stream.cuda_stream))
            return out

    def forward(self, x, p, state, verify=False, slots=None):
        """Return (output, pending). Prefill/decode advance state immediately."""
        batch, steps, heads = _validate(x, p, state, slots)
        if not x.q.is_cuda or (verify and steps > 5):
            raise ValueError("Expected CUDA projections and at most five verification positions")
        with torch.cuda.device(x.q.device):
            stream = torch.cuda.current_stream()
            out = torch.empty_like(x.q)
            journal = (torch.empty(batch, steps, heads, 3, D, device=x.q.device, dtype=FP)
                       if verify else None)
            args = _Arguments(*(t.data_ptr() for t in (*x, *p, state.memory, state.history, out)),
                              journal.data_ptr() if verify else None, batch, steps, heads,
                              slots.data_ptr() if slots is not None else None)
            _status(self.lib.cloudsllm_kda_forward(args, stream.cuda_stream))
            return out, Pending(self.lib, x, state, journal, stream, slots) if verify else None


class Shard:
    """One rank of the checkpoint's self_attn. All weights taken before fusion."""
    def __init__(self, read, rank, world, device):
        if world < 1 or HEADS % world or not 0 <= rank < world:
            raise ValueError("Invalid KDA tensor-parallel layout")
        self.heads = heads = HEADS // world
        hs = slice(rank * heads, (rank + 1) * heads)
        cs = slice(hs.start * D, hs.stop * D)
        channels = HEADS * D

        def load(name, expected, selection, dtype=BF):
            weight = read(name)
            if tuple(weight.shape) != expected or weight.dtype != dtype:
                raise ValueError(f"Invalid KDA weight {name}: {weight.shape} {weight.dtype}")
            return weight[selection].contiguous().to(device=device, copy=True)

        self.qkvg = torch.cat([load(f"{part}_proj.weight", (channels, HIDDEN), cs)
                               for part in "qkvg"], dim=0)
        self.fa = load("f_a_proj.weight", (D, HIDDEN), slice(None))
        self.fb = load("f_b_proj.weight", (channels, D), cs)
        self.beta = load("b_proj.weight", (HEADS, HIDDEN), hs)
        self.out = load("o_proj.weight", (HIDDEN, channels), (slice(None), cs))
        conv = torch.stack([load(f"{part}_conv1d.weight", (channels, 1, 4), cs, FP)
                            for part in "qkv"]).view(3, heads, D, 4)
        # Checkpoint A_log is padded to 128. Only the first 96 heads participate.
        self.params = Parameters(conv, load("A_log", (D,), hs, FP),
                                 load("dt_bias", (channels,), cs, FP).view(heads, D),
                                 load("o_norm.weight", (D,), slice(None), FP))

    def project(self, hidden):
        batch, steps, _ = hidden.shape
        shape = (batch, steps, self.heads, D)
        q, k, v, g = (item.contiguous().view(shape)
                      for item in F.linear(hidden, self.qkvg).chunk(4, dim=-1))
        f = F.linear(F.linear(hidden, self.fa), self.fb).view(shape)
        return Projected(q, k, v, f, g, F.linear(hidden, self.beta))

    def forward(self, hidden, state, kernel, verify=False, slots=None):
        """Return [B,T,7168] partial result for the caller's TP sum, plus Pending or None."""
        projected = self.project(hidden)
        y, pending = kernel.forward(projected, self.params, state, verify, slots)
        return F.linear(y.flatten(-2), self.out), pending
