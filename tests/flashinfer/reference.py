"""Kimi layer fixtures and independent PyTorch reference. For testing only."""
import json
import mmap
from pathlib import Path

import torch

H, I, E, K = 3584, 768, 448, 16


class Layer:
    def __init__(self, model, layer):
        self.file = None
        if model is not None:
            self.prefix = f"language_model.model.layers.{layer}.block_sparse_moe."
            with (Path(model) / "model.safetensors.index.json").open() as index:
                entries = json.load(index)["weight_map"]
            shards = {file for name, file in entries.items() if name.startswith(self.prefix)}
            if len(shards) != 1:
                raise ValueError("Expected one checkpoint shard for this MoE layer")
            name = shards.pop()
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError("Unexpected checkpoint shard name")
            path = Path(model) / name
            with path.open("rb") as f:
                size = int.from_bytes(f.read(8), "little")
                self.offset = size + 8
                self.header = json.loads(f.read(size))
                self.file = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)

    def tensor(self, suffix):
        entry = self.header[self.prefix + suffix]
        start, stop = entry["data_offsets"]
        raw = memoryview(self.file)[self.offset+start:self.offset+stop]
        dtype = {"U8": torch.uint8, "F32": torch.float32, "BF16": torch.bfloat16}[entry["dtype"]]
        return torch.frombuffer(raw, dtype=dtype).reshape(entry["shape"])

    def inputs(self, tokens):
        x = torch.randn(tokens, 7168, device="cuda", dtype=torch.bfloat16)
        if self.file is None:
            scores = torch.randn(tokens, 896, device="cuda").sigmoid()
            bias = 0
            latent = torch.randn(tokens, H, device="cuda")
        else:
            scores = (x.float() @ self.tensor("gate.weight").cuda().float().T).sigmoid()
            bias = self.tensor("gate.e_score_correction_bias").cuda().float()
            latent = x.float() @ self.tensor("routed_expert_down_proj.weight").cuda().float().T
        ids = (scores + bias).topk(K).indices
        mixing = scores.gather(1, ids)
        return latent, ids.int(), mixing / mixing.sum(1, keepdim=True)

    def local(self, rank):
        if self.file is None:
            weights = torch.randint(256, (E,3,I*H//2), dtype=torch.uint8, device="cuda")
            scales = torch.randint(118, 122, (E,3,I*H//32), dtype=torch.uint8, device="cuda")
            return weights, scales
        result = []
        for suffix, divisor in (("packed", 2), ("scale", 32)):
            local = torch.empty(E, 3, I*H//divisor, dtype=torch.uint8, device="cuda")
            staging = torch.empty(16, 3, I*H//divisor, dtype=torch.uint8)
            for start in range(0,E,16):
                for e in range(start,start+16):
                    for j, dimension in enumerate((0,1,0)):
                        key = f"experts.{(rank//4)*E+e}.w{j+1}.weight_{suffix}"
                        src = self.tensor(key).chunk(4, dimension)[rank%4]
                        expected = (H,I//divisor) if j==1 else (I,H//divisor)
                        if src.dtype != torch.uint8 or tuple(src.shape) != expected:
                            raise ValueError(key)
                        staging[e-start,j].view(src.shape).copy_(src)
                local[start:start+16].copy_(staging)
            result.append(local)
        return tuple(result)


def reorder(src, divisor):
    """Recover GEMM1 pairs [up_i,gate_i], then 128-tile epilogue and scale layout."""
    e = len(src)
    first = torch.stack([src[:,2].view(e,I,-1),src[:,0].view(e,I,-1)], dim=2)
    down = src[:,1].view(e,H,-1)

    def layout(t, r, c):
        rows = t.reshape(e,r//32,8,4,c).transpose(2,3).reshape(e,r,c)
        if divisor == 32:
            rows = rows.reshape(e,r//128,4,32,c//4,4).permute(0,1,4,3,2,5)
        return rows.contiguous().view(e,r,c)

    return layout(first,2*I,H//divisor), layout(down,H,I//divisor)


def dequant(packed, scales, projection):
    r = H if projection == 1 else I
    values = torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6.,-0.,-.5,-1.,-1.5,-2.,-3.,-4.,-6.],
                          device=packed.device)
    x = packed[projection]
    codes = torch.stack((x & 15, x >> 4), dim=-1).view(-1,32)
    return torch.ldexp(values[codes.long()], scales[projection].int().view(-1,1)-127).view(r,-1)


def quantize(x):
    grouped = x.reshape(-1,32).float()
    exp = torch.ceil(torch.log2(grouped.abs().amax(dim=1)/448)).clamp(-126,127)
    bits = torch.ldexp(grouped, -exp.int()[:,None]).clamp(-448,448).to(torch.float8_e4m3fn)
    return bits.reshape_as(x), (exp+127).to(torch.uint8).reshape(*x.shape[:-1],-1)


def expand(bits, scales):
    return torch.ldexp(bits.view(torch.float8_e4m3fn).float().view(-1,32),
                       scales.view(-1,1).int()-127).reshape_as(bits)


def situglu(gate, up):
    return (4 * torch.tanh(gate/4) * torch.sigmoid(gate)) * (25 * torch.tanh(up/25))


def expected(raw, x, effective, ids, mixing, rank, mxfp8):
    """Kernel-matched and unquantized references for the same selected experts."""
    local = ids - E * (rank//4)
    golden, ideal = torch.zeros_like(x), torch.zeros_like(x)
    weights, scales = raw
    for expert in local[(local >= 0) & (local < E)].unique().tolist():
        rows, slots = (local == expert).nonzero(as_tuple=True)
        w1, w2, w3 = (dequant(weights[expert],scales[expert],j) for j in range(3))
        combined = torch.cat([effective[rows], x[rows]])
        hidden = situglu(combined @ w1.T, combined @ w3.T)
        act, high = hidden.chunk(2)
        rounded = expand(*quantize(act)) if mxfp8 else act.bfloat16().float()
        output, high_output = (torch.cat([rounded, high]) @ w2.T).chunk(2)
        coeff = mixing[rows,slots,None].float()
        golden[rows] += output.bfloat16().float() * coeff
        ideal[rows] += high_output * coeff
    return golden, ideal


def metrics(got, expected):
    diff = got.float() - expected.float()
    return {"rel_L2": float(diff.norm()/expected.float().norm().clamp_min(1e-20)),
            "max_abs": float(diff.abs().amax())}
