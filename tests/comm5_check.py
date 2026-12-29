"""No weights. Run each case in fresh eight-rank processes with the extension on PYTHONPATH."""
import argparse
import os

import torch
import torch.distributed as dist
from tools.network_probe import rendezvous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("nccl", "nvls", "mismatch"))
    case = parser.parse_args().case
    rank = int(os.environ["LOCAL_RANK"])
    os.environ.update(CLOUDSLLM_KDA3="0", CLOUDSLLM_TAIL3="0", CLOUDSLLM_WIDE4="1",
                      CLOUDSLLM_INDEX3="1", CLOUDSLLM_INDEX3_NCCL="1",
                      CLOUDSLLM_LOCAL_KV4=str(int(case == "nvls")),
                      CLOUDSLLM_SCORE5_AUDIT=str(int(case == "mismatch" and rank == 7)))
    try:
        try:
            group, rank = rendezvous()
        except ValueError as exc:
            if case != "mismatch" or str(exc) != "Inconsistent TP8 modes: CLOUDSLLM_SCORE5_AUDIT":
                raise
        else:
            if case == "mismatch":
                raise AssertionError("Entered NCCL with conflicting audit settings")
            ranks = group.gather(torch.tensor([rank], device="cuda", dtype=torch.int32))
            assert ranks.flatten().tolist() == list(range(8))
            del group
        dist.barrier()
        if not rank:
            print("comm5", case, "passed", flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
