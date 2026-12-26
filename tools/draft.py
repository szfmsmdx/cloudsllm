"""Independent eager DFlash2 reference for RadixArk/Kimi-K3.1-Dflash2-Preview.

Configuration and weights: https://huggingface.co/RadixArk/Kimi-K3.1-Dflash2-Preview
Local two-tap convolution and path selector:
https://sgl-project.github.io/SpecForge/concepts/DFlash2.html

The target provides token embeddings, its LM head, and six *un-normalized*
AttnRes mixtures (after layers 7/23/51/67/83/91, immediately before the NEXT
layer's input RMSNorm). Cache only committed target rows, never the draft's
mask rows. The anchor is the target-sampled token just after these rows.
"""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F

from tools.weight_map import read_header


TAPS = (7, 23, 51, 67, 83, 91)
WIDTH = 5
WINDOW = 1024
CONTEXT = 1 << 20
MASK_ID = 163824
HIDDEN = 7168
VOCAB = 163840
TOP_K = 32
RANK = 256
HEADS = 96
LAYERS = 5
LATENT = 512
ROTARY = 64
KV = LATENT + ROTARY
SCALE = (1 + 0.1 * math.log(32.0)) ** 2 / math.sqrt(192)


def _norm(x, w):
    z = x.float()
    return (z * torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + 1e-5) * w).to(x.dtype)


def _yarn_freq(device):
    """64-channel interleaved YaRN. Equal mscale terms cancel in the rotation."""
    def boundary(turns):
        return ROTARY * math.log(32768 / (turns * 2 * math.pi)) / (2 * math.log(50000))

    lo, hi = math.floor(boundary(32)), math.ceil(boundary(1))
    i = torch.arange(ROTARY // 2, device=device, dtype=torch.float32)
    ramp = ((i - lo) / (hi - lo)).clamp(0, 1)
    base = 50000.0 ** (i * (2.0 / ROTARY))
    return (1.0 - ramp) / base + ramp / (32.0 * base)


def _rotate(x, phases):
    even, odd = x.float().unflatten(-1, (-1, 2)).unbind(dim=-1)
    cos, sin = phases
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos),
                       dim=-1).flatten(-2).to(x.dtype)


def _encode(x):
    # FP8 E4M3FN at unit scale. Keep raw bytes for indexing on CPU as well.
    return x.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)


def _decode(x):
    return x.view(torch.float8_e4m3fn).bfloat16()


def _conv(x, coefficients):
    """Block-local convolution. Tap zero is current, tap one is previous."""
    now, prev = coefficients.unbind(dim=-2)
    shifted = F.pad(x[:, :-1], (0, 0, 1, 0))
    return (x.float() * now + shifted.float() * prev).to(x.dtype)


def _filters(z, base, projection):
    # Both halves come from the pre-norm input, including the output filter.
    dynamic = F.linear(z, projection).unflatten(-1, (2, 2, z.shape[-1] // 16))
    return (dynamic.float().repeat_interleave(16, dim=-1) + base.float()).unbind(dim=-3)


def _visible(lengths, window):
    """Read physical circular slots followed by the in-flight causal block."""
    slots = torch.arange(window, device=lengths.device)
    last = lengths[:, None] - 1
    old = last - (last - slots).remainder(window)
    query = lengths[:, None] + torch.arange(WIDTH, device=lengths.device)
    key = torch.cat((old, query), dim=1)
    distance = query[:, :, None] - key[:, None, :]
    return (key[:, None, :] >= 0) & (distance >= 0) & (distance < window)


class Proposal(NamedTuple):
    tokens: torch.Tensor             # int64 [B,4], excludes anchor
    candidate_ids: torch.Tensor      # int64 [B,4,32]
    conditional_probs: torch.Tensor  # FP32 [B,4,32], in candidate_ids order


def select(anchor, ids, unary, projected, predecessor, successor, uniforms):
    """Draw the path at T=1. Each q row conditions on the token actually drawn.

    The target's top-p filter belongs in p, outside this proposal distribution.
    No smoothing or renormalization of q is permitted between sampling and
    verification. Use different random numbers for target acceptance/correction.
    """
    if (anchor.ndim != 1 or uniforms.shape != ids.shape[:2] or ids.shape != unary.shape
            or ids.shape[:2] != (len(anchor), WIDTH - 1) or projected.shape[:2] != ids.shape[:2]):
        raise ValueError("Invalid DFlash2 selector dimensions")
    if uniforms.dtype != torch.float32:
        raise TypeError("Selector requires FP32 uniforms")
    torch._assert_async(((uniforms >= 0) & (uniforms < 1)).all(), "Expected uniforms in [0,1)")
    tokens, rows = [], []
    last = anchor
    for t in range(WIDTH - 1):
        keys = successor[ids[:, t]]
        query = predecessor[last] * projected[:, t]
        transition = torch.bmm(keys, query.unsqueeze(-1)).squeeze(-1)
        q = torch.softmax(unary[:, t].float() + transition.float(), dim=-1)
        cdf = q.cumsum(dim=-1)
        mass = cdf[:, -1:]
        cutoff = torch.minimum(uniforms[:, t:t + 1] * mass,
                               torch.nextafter(mass, torch.zeros_like(mass)))
        ix = (cdf <= cutoff).sum(dim=-1, keepdim=True)
        last = ids[:, t].gather(1, ix).squeeze(-1)
        tokens.append(last)
        rows.append(q)
    return Proposal(torch.stack(tokens, dim=1), ids, torch.stack(rows, dim=1))


@dataclass
class Cache:
    storage: torch.Tensor  # [layers,B,window,576] uint8 representing FP8
    lengths: torch.Tensor  # [B] absolute positions of the next anchor

    @classmethod
    def empty(cls, batch, device):
        return cls(torch.zeros(LAYERS, batch, WINDOW, KV, device=device, dtype=torch.uint8),
                   torch.zeros(batch, device=device, dtype=torch.long))

    def reset(self, rows):
        """Invalidate rows before reuse. Masking also hides stale physical slots."""
        self.lengths[rows] = 0


class Draft:
    """Read BF16 draft weights by exact safetensors keys via read(name).

    embedding and lm_head can be the two distinct target weight tensors or
    callbacks. A callback must return global embeddings/logits (including the
    caller's TP collectives). Execute one selector per replica and broadcast its
    Proposal to the target workers to avoid divergent RNG or top-k tie breaks.
    """
    @staticmethod
    def layer_shapes():
        shapes = {
            "input_layernorm.weight": (HIDDEN,),
            "post_attention_layernorm.weight": (HIDDEN,),
            "self_attn.q_a_proj.weight": (1536, HIDDEN),
            "self_attn.q_a_layernorm.weight": (1536,),
            "self_attn.q_b_proj.weight": (HEADS * 192, 1536),
            "self_attn.kv_a_proj_with_mqa.weight": (KV, HIDDEN),
            "self_attn.kv_a_layernorm.weight": (LATENT,),
            "self_attn.kv_b_proj.weight": (HEADS * 256, LATENT),
            "self_attn.o_proj.weight": (HIDDEN, HEADS * 128),
            "mlp.up_proj.weight": (14336, HIDDEN),
            "mlp.gate_proj.weight": (14336, HIDDEN),
            "mlp.down_proj.weight": (HIDDEN, 14336),
        }
        for branch in ("attention_conv", "mlp_conv"):
            shapes[branch + ".base_kernel"] = (2, 2, HIDDEN)
            shapes[branch + ".kernel_projection.weight"] = (4 * (HIDDEN // 16), HIDDEN)
        return shapes

    @classmethod
    def from_checkpoint(cls, draft_dir, model_dir, device):
        """Load the single draft shard plus only the target embeddings/head."""
        def reader(path):
            index = {name: (dtype, shape, start, length)
                     for name, dtype, shape, start, length in read_header(path)}
            data = torch.from_file(str(path), size=path.stat().st_size, dtype=torch.uint8)

            def read(key):
                dtype, shape, start, length = index[key]
                if dtype != "BF16":
                    raise ValueError(f"Expected BF16 weight {key}")
                return data[start:start + length].view(torch.bfloat16).view(shape).to(device)
            return read

        draft = reader(Path(draft_dir) / "model.safetensors")
        target = reader(Path(model_dir) / "model-00094-of-000096.safetensors")
        return cls(draft, target("language_model.model.embed_tokens.weight"),
                   target("language_model.lm_head.weight"))

    def __init__(self, read, embedding, lm_head):
        def tensor(name, *shape):
            value = read(name)
            if value.dtype != torch.bfloat16 or tuple(value.shape) != shape:
                raise ValueError(f"Invalid BF16 draft tensor {name}, expected {shape}")
            if hasattr(self, "fc") and value.device != self.fc.device:
                raise ValueError(f"Wrong device for {name}")
            return value

        self.fc = tensor("fc.weight", HIDDEN, len(TAPS) * HIDDEN)
        self.hidden_norm = tensor("hidden_norm.weight", HIDDEN)
        self.norm = tensor("norm.weight", HIDDEN)
        self.projection = tensor("candidate_selector.hidden_projection.weight", RANK, HIDDEN)
        self.predecessor = tensor("candidate_selector.predecessor_codebook", VOCAB, RANK)
        self.successor = tensor("candidate_selector.successor_codebook", VOCAB, RANK)
        for weight in (embedding, lm_head):
            if not callable(weight) and (weight.shape != (VOCAB, HIDDEN)
                                        or weight.dtype != torch.bfloat16
                                        or weight.device != self.fc.device):
                raise ValueError("Expected the target's full BF16 embedding and LM head")
        self.embedding, self.lm_head = embedding, lm_head
        self.freq = _yarn_freq(self.fc.device)
        self.layers = []
        shapes = self.layer_shapes()
        for layer in range(LAYERS):
            self.layers.append({name: tensor(f"layers.{layer}.{name}", *shape)
                                for name, shape in shapes.items()})

    def cache(self, batch):
        return Cache.empty(batch, self.fc.device)

    def _phases(self, positions):
        angle = positions.float()[..., None] * self.freq
        return angle.cos(), angle.sin()

    @staticmethod
    def _kv(z, phases, layer):
        latent, pos = F.linear(z, layer["self_attn.kv_a_proj_with_mqa.weight"]).split(
            (LATENT, ROTARY), dim=-1)
        latent = _norm(latent, layer["self_attn.kv_a_layernorm.weight"])
        return _encode(torch.cat((latent, _rotate(pos, phases)), dim=-1))

    @torch.no_grad()
    def append(self, cache, features, counts=None):
        """Commit only the first counts[b] target rows of each batch element.

        For long prefill we only project the final window. For verification,
        counts includes the anchor, never the bonus/replacement token.
        """
        batch = cache.lengths.numel()
        if (features.ndim != 4 or features.shape[0] != batch
                or features.shape[2:] != (len(TAPS), HIDDEN)
                or features.device != self.fc.device or features.dtype != torch.bfloat16):
            raise ValueError("Expected target AttnRes features BF16 [B,T,6,7168]")
        steps = features.shape[1]
        if counts is None:
            counts = torch.full_like(cache.lengths, steps)
        if (counts.shape != (batch,) or counts.dtype not in (torch.long, torch.int32)
                or counts.device != self.fc.device):
            raise ValueError("Expected [B] integer counts on the draft device")
        torch._assert_async(((counts >= 0) & (counts <= steps) &
                             (cache.lengths + counts <= CONTEXT)).all(), "Invalid target prefix")
        if not steps:
            return
        n = min(steps, WINDOW)
        offsets = (counts.long() - n).clamp_min(0)[:, None] + torch.arange(n, device=features.device)
        if steps > WINDOW:
            features = features.gather(1, offsets[..., None, None].expand(-1, -1, len(TAPS), HIDDEN))
        positions = cache.lengths[:, None] + offsets
        slots = positions.remainder(WINDOW)[..., None].expand(-1, -1, KV)
        valid = (offsets < counts[:, None])[..., None]
        phases = self._phases(positions)
        z = _norm(F.linear(features.flatten(2), self.fc), self.hidden_norm)
        for layer, storage in zip(self.layers, cache.storage):
            rows = self._kv(z, phases, layer)
            storage.scatter_(1, slots, torch.where(valid, rows, storage.gather(1, slots)))
        cache.lengths.add_(counts)

    def _attention(self, z, layer, phases, visible, stored):
        # Absorb the up-projection into Q and O. Do not materialize a
        # [B,window,96,256] expanded KV history on every speculative step.
        qa = _norm(F.linear(z, layer["self_attn.q_a_proj.weight"]),
                   layer["self_attn.q_a_layernorm.weight"])
        q = F.linear(qa, layer["self_attn.q_b_proj.weight"]).unflatten(-1, (HEADS, 192))
        k_up, v_up = layer["self_attn.kv_b_proj.weight"].view(HEADS, 256, LATENT).chunk(2, dim=1)
        q_content = torch.einsum("bthd,hdk->bthk", q[..., :128], k_up)
        q_position = _rotate(q[..., 128:], tuple(item.unsqueeze(2) for item in phases))
        query = torch.cat((q_content, q_position), dim=-1)
        kv = _decode(torch.cat((stored, self._kv(z, phases, layer)), dim=1))
        scores = torch.einsum("bthk,bsk->bths", query.float(), kv.float()) * SCALE
        probs = scores.masked_fill(~visible[:, :, None], -torch.inf).softmax(dim=-1)
        latent = torch.einsum("bths,bsk->bthk", probs, kv[..., :LATENT].float())
        value = torch.einsum("bthk,hdk->bthd", latent.to(z.dtype), v_up)
        return F.linear(value.flatten(-2), layer["self_attn.o_proj.weight"])

    @torch.no_grad()
    def propose(self, cache, anchor, uniforms=None):
        """Return four tokens, strict top-32 IDs and exact conditional q rows."""
        batch = cache.lengths.numel()
        if (anchor.shape != (batch,) or anchor.dtype not in (torch.int32, torch.long)
                or anchor.device != self.fc.device):
            raise ValueError("Expected one integer anchor ID per sequence on the draft device")
        torch._assert_async(((anchor >= 0) & (anchor < VOCAB) &
                             (cache.lengths + WIDTH <= CONTEXT)).all(), "Invalid anchor or context")
        if uniforms is None:
            uniforms = torch.rand(batch, WIDTH - 1, device=anchor.device, dtype=torch.float32)
        masks = anchor.new_full((batch, WIDTH - 1), MASK_ID)
        ids = torch.cat((anchor[:, None], masks), dim=1)
        x = self.embedding(ids) if callable(self.embedding) else F.embedding(ids, self.embedding)
        positions = cache.lengths[:, None] + torch.arange(WIDTH, device=x.device)
        phases = self._phases(positions)
        visible = _visible(cache.lengths, WINDOW)
        for layer, stored in zip(self.layers, cache.storage):
            z = _norm(x, layer["input_layernorm.weight"])
            before, after = _filters(z, layer["attention_conv.base_kernel"],
                                     layer["attention_conv.kernel_projection.weight"])
            attn = self._attention(_conv(z, before), layer, phases, visible, stored)
            x = x + _conv(attn, after)
            z = _norm(x, layer["post_attention_layernorm.weight"])
            before, after = _filters(z, layer["mlp_conv.base_kernel"],
                                     layer["mlp_conv.kernel_projection.weight"])
            z = _conv(z, before)
            mid = F.silu(F.linear(z, layer["mlp.gate_proj.weight"]))
            mlp = F.linear(mid * F.linear(z, layer["mlp.up_proj.weight"]),
                           layer["mlp.down_proj.weight"])
            x = x + _conv(mlp, after)
        hidden = _norm(x[:, 1:], self.norm)
        logits = self.lm_head(hidden) if callable(self.lm_head) else F.linear(hidden, self.lm_head)
        if logits.shape != (batch, WIDTH - 1, VOCAB):
            raise ValueError("Expected global target LM head logits [B,4,163840]")
        unary, ids = logits.topk(TOP_K, dim=-1)
        return select(anchor, ids, unary, F.linear(hidden, self.projection),
                      self.predecessor, self.successor, uniforms)
