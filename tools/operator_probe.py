"""Reduce eight-rank Kimi Verify graph diagnostics, not uninstrumented timings."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
import math
from pathlib import Path
from statistics import median

MARKERS = ("layer", "attn_core", "attn_core_end", "ffn", "ffn_core", "ffn_core_end", "layer_end")
REPLICATED = ("name", "contexts", "rep", "mode", "anchor", "seed", "coins", "keep", "output")


def stage_ms(events):
    if (len(events) != 653 or events[0][0] != "begin" or events[0][2] != 0
            or events[-1][0] != "end"):
        raise ValueError("expected a complete 93-layer target forward")
    ts = [e[2] for e in events]
    if not all(map(math.isfinite, ts)) or ts != sorted(ts):
        raise ValueError("invalid clock order")

    ms = defaultdict(float, target=ts[-1], inputs=ts[1], head=ts[-1] - ts[-2],
                     layers=ts[-2] - ts[1])
    for i in range(93):
        layer = events[1+7*i:8+7*i]
        if (tuple(x[0] for x in layer) != MARKERS or layer[0][1] != i or layer[-1][1] != i
                or layer[1][1] != int(i % 4 == 3 or i == 92)):
            raise ValueError(f"wrong markers or attention kind at layer {i}")
        kind = "dsa" if layer[1][1] else "kda"
        start, attn, exit_, ffn, core, tail, end = [e[2] for e in layer]
        if i:
            ms["between"] += start - ts[7*i]
        ms[kind] += ffn - start
        ms[kind + "_core"] += exit_ - attn
        ms["attn_entry"] += attn - start
        ms["attn_exit"] += ffn - exit_
        ms["ffn"] += end - ffn
        ms["ffn_mix"] += core - ffn
        ms["ffn_core"] += tail - core
        ms["ffn_tail"] += end - tail
        key = "moe" if i else "dense"
        ms[key] += tail - core
        ms["ffn_" + key] += end - ffn
    return dict(ms)


def summarize(ranks):
    if len(ranks) != 8:
        raise ValueError("expected eight rank streams")
    samples = defaultdict(list)
    contexts = {}
    for rows in zip(*ranks, strict=True):
        ref = rows[0]
        name = ref["name"]
        for rank, row in enumerate(rows):
            if row["rank"] != rank or any(row[k] != ref[k] for k in REPLICATED):
                raise ValueError(f"{name}: rank {rank} disagrees")
        if (ref["mode"] != "graph" or ref["rep"] != len(samples[name])
                or contexts.setdefault(name, ref["contexts"]) != ref["contexts"]):
            raise ValueError(f"{name}: wrong mode, repetition or shape")
        keep = ref["keep"]
        if (not keep or len(keep) != len(ref["contexts"]) or any(not 1 <= n <= 5 for n in keep)
                or [x[0] for x in ref["output"]] != keep):
            raise ValueError(f"{name}: invalid commit")
        parts = [stage_ms(row["events"]) for row in rows]
        samples[name].append({k: max(p[k] for p in parts) for k in parts[0]})
    if not samples or any(len(s) != 8 for s in samples.values()):
        raise ValueError("expected eight measured replays per case")
    return {name: {k: median(r[k] for r in s) for k in s[0]} for name, s in samples.items()}


def report(folder):
    with ExitStack() as files:
        ranks = [files.enter_context((folder / f"vs-rank{r}.jsonl").open(encoding="utf-8"))
                 for r in range(8)]
        return summarize([map(json.loads, stream) for stream in ranks])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(report(parser.parse_args().folder), allow_nan=False, indent=2))
