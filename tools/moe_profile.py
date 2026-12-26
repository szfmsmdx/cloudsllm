"""Summarize rank-0 MoE diagnostics. Each observation is one paired EP chunk."""

import argparse
import csv
import sys
from collections import defaultdict
from statistics import mean


FIELDS = ("routes", "active", "peak", "tiles8", "tiles32", "tiles64")
EXPERT_BYTES = 3 * 768 * 3584 * 17 // 32


def observations(lines):
    first = None
    for number, line in enumerate(lines, 1):
        _, marker, text = line.partition("moe_profile ")
        if not marker:
            continue
        try:
            row = {k: int(v) for k, v in (entry.split("=") for entry in text.split())}
            layer, n, ep = row["layer"], row["tokens"], row["ep"]
            routes, active, peak, t8, t32, t64 = (row[k] for k in FIELDS)
        except (KeyError, ValueError) as error:
            raise ValueError(f"Malformed MoE record on line {number}") from error
        if not (1 <= layer <= 92 and 1 <= n <= 2048 and 0 <= peak <= n
                and 0 <= active <= 448 and active <= t64 <= t32 <= t8 <= routes
                and peak <= routes <= peak * active):
            raise ValueError(f"Invalid MoE counts on line {number}")
        if first is None and ep == 0:
            first = row
        elif first is not None and ep == 1 and layer == first["layer"] and n == first["tokens"]:
            if routes + first["routes"] != n * 16:
                raise ValueError(f"Incomplete top-16 routes on line {number}")
            yield layer, n, [max(first[key], row[key]) for key in FIELDS]
            first = None
        else:
            raise ValueError(f"Unpaired EP record on line {number}")
    if first is not None:
        raise ValueError("Last EP record is missing its peer")


def summarize(lines, by_layer=False):
    groups = defaultdict(list)
    for layer, n, counts in observations(lines):
        groups[n, layer if by_layer else "all"].append(counts)
    if not groups:
        raise ValueError("No paired MoE records")
    yield ["tokens", "layer", "samples", *("mean_max_" + k for k in FIELDS), "mean_max_weight_GB"]
    for (n, layer), rows in sorted(groups.items()):
        values = [mean(column) for column in zip(*rows)]
        yield [n, layer, len(rows), *(round(value, 3) for value in values),
               round(values[1] * EXPERT_BYTES / 1e9, 5)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=argparse.FileType("r"))
    parser.add_argument("--by-layer", action="store_true")
    args = parser.parse_args()
    csv.writer(sys.stdout).writerows(summarize(args.log, args.by_layer))
