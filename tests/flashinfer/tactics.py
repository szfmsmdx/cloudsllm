"""Write one tactic profile from a single precision/rank/layer benchmark."""
import argparse
import json
import math
from pathlib import Path
import sys


def profile(records, minimum):
    baseline, selected, mode = {}, {}, None
    real = False
    for row in records:
        kind = row["event"]
        if kind == "open":
            real = row["weights"] == row["routing"] == "checkpoint"
        if kind not in ("default", "recheck"):
            continue
        current = (row["precision"], row["route"], bool(row["deferred"]), bool(row["pdl"]),
                   row["rank"], row["layer"])
        if row.get("profile") == "k31":
            n = row["tokens"]
            if current[:3] != ("front", "packed" if n <= 64 else "fp32", n <= 73):
                raise ValueError("inconsistent K3.1 mode")
            current = ("k31","k31",2,*current[3:])
        if mode is None:
            mode = current
        if not real or mode != current or not row["include_route_encoding"]:
            raise ValueError("require one checkpoint-gated benchmark with native route encoding")
        n, elapsed = row["tokens"], row["median_ms"]
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("invalid timing")
        if kind == "default":
            if n in baseline:
                raise ValueError("duplicate shape")
            baseline[n] = elapsed
        elif row["tile"] > 0 and row["tactic"] >= 0 and elapsed < baseline[n] * (1-minimum):
            selected[n] = (row["tile"],row["tactic"])
    if not selected:
        return None
    precision = ["bf16","mxfp8","front","k31"].index(mode[0])
    route = ["bf16","fp32","packed","k31"].index(mode[1])
    return (f"fi072 {precision} {route} {int(mode[2])} {int(mode[3])}\n"
            + "".join(f"{n} {tile} {tactic}\n" for n,(tile,tactic) in sorted(selected.items())))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--minimum",type=float,default=.03,help="minimum measured improvement over default")
    args=p.parse_args()
    if not 0 <= args.minimum < 1:
        p.error("minimum must be in [0,1)")
    with args.input.open() as f:
        contents=profile((json.loads(line) for line in f if line.startswith("{")), args.minimum)
    if not contents:
        sys.exit("No qualifying overrides. Leave CLOUDSLLM_FI_TACTICS unset.")
    with args.output.open("x") as f:
        f.write(contents)


if __name__ == "__main__":
    main()
