"""Estimate per-rank resource time from native diagnostics and measured rates.

The estimates are conditional on the stated layout, one HBM read per active
weight and large-message empirical rates. They omit non-matrix operations,
scratch traffic, CTA tails, launch costs, imbalance outside the MoE and the
draft. They are not physical peaks or acceptance results.
"""
import argparse
import json
import math
from pathlib import Path
import statistics

RATE_NAMES = {
    "hbm": ("copy_read_write", "TB/s"),
    "h2d": ("host_to_device", "GB/s"),
    "d2h": ("device_to_host", "GB/s"),
    "gemm": ("bf16_16384x7168x1536", "TFLOP/s"),
    "reduce": ("allreduce_bus_16384x7168", "GB/s"),
    "exchange": ("alltoall_out_16384x7168", "GB/s"),
}


def rates(lines):
    observations = {}
    for line in lines:
        if not line.startswith("{"):
            continue
        obj = json.loads(line)
        name = obj.get("name")
        if name in observations:
            raise ValueError(f"Duplicate measurement {name}")
        observations[name] = obj
    result = {}
    for key, (name, unit) in RATE_NAMES.items():
        record = observations.get(name, {})
        values = record.get("rates", [])
        if (record.get("unit") != unit or len(values) != 8
                or not all(x > 0 and math.isfinite(x) for x in values)):
            raise ValueError(f"Need a complete eight-rank measurement for {name}")
        result[key] = statistics.median(values)
    return result


def estimate(row, r):
    phase, b, t = row["phase"], row["batch"], row["steps"]
    span, visible, ms = row["span"], row["visible"], row["total_ms"]
    if not (ms > 0 and math.isfinite(ms) and b > 0):
        raise ValueError("Invalid event timing or batch")
    if phase in ("restore", "evict"):
        nbytes = b*24*8*(576+256)
        key = "h2d" if phase == "restore" else "d2h"
        return dict(pages=b, bytes=nbytes, host_ms=nbytes/r[key]/1e6)
    if phase in ("checkpoint_load", "checkpoint_save"):
        if b != 1 or t != 0:
            raise ValueError("Expected one checkpoint per transfer")
        nbytes = 69*12*(128*128*4+3*3*128*2) + 5*1024*576+8
        key = "h2d" if phase == "checkpoint_load" else "d2h"
        return dict(checkpoints=b, bytes=nbytes, host_ms=nbytes/r[key]/1e6)
    if phase not in ("prefill", "verify", "single") or not 1 <= b <= 48 or not 1 <= t <= span <= 2**20:
        raise ValueError("Invalid forward shape")
    if not b*t*(t+1)//2 <= visible <= b*t*span or (phase == "verify" and t != 5):
        raise ValueError("Invalid visibility or verification width")
    width, rows, latent, vocab = 7168, b*t, 3584, 163840
    outputs = rows if phase == "verify" else b
    q = (rows+7)//8
    aligned = (span+63)//64*64
    selected = min(aligned, 2048)
    critical = row["critical_experts"]
    routes = row["critical_routes"]
    if not 92*8 <= critical <= 92*448 or not rows*92*8 <= routes <= rows*92*16:
        raise ValueError("Invalid per-layer maximum EP totals")

    # Rank-local dense matrices. Exclude the FP32 top-16 router; it may run
    # on a different unit. The DSA query/head projections run on q rows.
    ffn = 3*width*(33792//8) + 92*(3*width*768 + 2*width*latent)
    kda = 69*(5*width*1536 + width*128 + 128*1536 + width*12)
    dsa = 24*(width*(1536+576+128+2*1536))
    if span > 2048:
        dsa += 24*(1536*4096 + width*32)
    heads = 24*96*(1536*192 + 2*128*512)
    head = width*(vocab//8)
    expert = 3*768*latent
    weight_bytes = (ffn+kda+dsa+heads+head)*2 + critical*expert*17//32
    # One read and one write of each active FP32 recurrent state. Omit
    # replay reads, activations and additional KV traffic from this floor.
    state_bytes = 2*4*b*69*12*128**2
    macs = (ffn+kda+dsa)*rows + heads*q + head*outputs + routes*expert
    macs += 24*q*96*selected*(576+512)
    if span > 2048:
        macs += 24*visible*32*128//8
    # Standard eight-rank ring-equivalent all-reduce bus bytes. The score
    # and result all-to-alls use the outgoing nonlocal payload convention.
    reductions = rows*(94*width*2 + 92*(width+latent)*4)
    reduce_bus = reductions*2*7//8
    # Replicated input, sharded FP32 router, one all-gather of global IDs
    # and coefficients per layer. Each rank contributes one local slice.
    gate_rows = row.get("gate_gather_rows", 0)
    if type(gate_rows) is not int or not 0 <= gate_rows < rows or (gate_rows and 8*gate_rows < rows):
        raise ValueError("Invalid row-sharded gate count")
    # Column sharding gathers FP32 expert probabilities before global top-k.
    gate_cols = row.get("gate_gather_cols", 0)
    if (type(gate_cols) is not int or gate_cols not in (0,112,224,448)
            or (gate_cols and gate_rows)):
        raise ValueError("Invalid column-sharded gate count")
    gate_bus = 92*(gate_rows*32 + gate_cols*rows)*4*7
    reduce_bus += gate_bus
    # The optional FFN path scatters the FP32 sum and gathers BF16 outputs.
    # Weights stay resident in full. Only local rows need the expansion GEMM.
    scattered = row.get("ffn_rs_layers", 0)
    if type(scattered) is not int or not 0 <= scattered <= 92 or (scattered and rows % 8):
        raise ValueError("Invalid FFN reduce-scatter count or shape")
    reduce_bus -= scattered*rows*((width+latent)*4-width*2)*7//8
    macs -= scattered*rows*width*latent*7//8
    # For variable-width peer pushes, report mean nonlocal bytes per rank.
    positions = row.get("pushed_positions", q*8*aligned if span > 2048 else 0)
    if not 0 <= positions <= q*8*aligned:
        raise ValueError("Impossible score traffic")
    exchange = 24*(positions*4//8 + q*96*128*2)*7//8
    hbm_ms = (weight_bytes+state_bytes)/r["hbm"]/1e9
    compute_ms = 2*macs/r["gemm"]/1e9
    fabric_ms = reduce_bus/r["reduce"]/1e6 + exchange/r["exchange"]/1e6
    return dict(weight_gb=weight_bytes/1e9, recurrent_gb=state_bytes/1e9,
                expert_weight_gb=critical*expert*17/32/1e9, tflop=2*macs/1e12,
                reduce_bus_gb=reduce_bus/1e9, gate_gather_bus_gb=gate_bus/1e9,
                ffn_rs_layers=scattered, exchange_out_gb=exchange/1e9,
                hbm_ms=hbm_ms, bf16_ms=compute_ms, fabric_ms=fabric_ms,
                resource_floor_ms=max(hbm_ms, compute_ms, fabric_ms))


def summarize(log, measured):
    records = []
    for line in log:
        _, marker, raw = line.partition("gpu_pass ")
        if not marker:
            continue
        row = json.loads(raw)
        stages = row["stage_ms"]
        if not all(math.isfinite(v) and v >= 0 for v in stages.values()):
            raise ValueError("Non-finite stage timing")
        if abs(sum(stages.values())-row["total_ms"]) > max(.03, row["total_ms"]*.01):
            raise ValueError("Stage times do not add up")
        record = {k: row[k] for k in ("phase", "batch", "steps", "span", "visible", "total_ms")}
        record["estimate"] = estimate(row, measured)
        record["stage_ms"] = dict(sorted(stages.items(), key=lambda x: -x[1]))
        records.append(record)
    if not records:
        raise ValueError("No rank-0 CUDA event records found")
    return {"rates": measured, "passes": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    with args.node.open() as node, args.log.open() as log:
        print(json.dumps(summarize(log, rates(node)), allow_nan=False, indent=2))
