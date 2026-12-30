"""Single GPU, no weights: qualify small verification routes against FP32 ATen.

python3 tests/router7_check.py build/gpu/_cloudsllm.so
Run CLOUDSLLM_ROUTER7=1 CLOUDSLLM_ROUTER7_AUDIT=1 separately on real
activations, with graph capture disabled for the synchronous TP8 check.
"""
import argparse
import ctypes as ct
from pathlib import Path

import torch


def native(logits, bias, inplace=False):
    scores = logits.sigmoid_() if inplace else logits.sigmoid()
    ids = (scores + bias).topk(16, -1, True, True).indices
    weights = scores.gather(1, ids)
    return ids, weights.div_(weights.sum(1, True))


def fused_kernel(library):
    launch = ct.CDLL(str(library.resolve())).cloudsllm_router3
    launch.argtypes = [ct.c_int] + [ct.c_void_p] * 5
    launch.restype = ct.c_int

    def run(logits, bias):
        rows = logits.size(0)
        ids = torch.empty((rows, 16), device=logits.device, dtype=torch.int64)
        weights = torch.empty_like(ids, dtype=torch.float32)
        rc = launch(rows, logits.data_ptr(), bias.data_ptr(), weights.data_ptr(),
                    ids.data_ptr(), torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"cloudsllm_router3 rows={rows} cudaError_t={rc}")
        return ids, weights

    # A rejected call must fail on the host (cudaErrorInvalidValue), not
    # enqueue a kernel with a partial verification group or a misaligned load.
    logits = torch.zeros((512, 896), device="cuda")
    bias = torch.zeros(896, device="cuda")
    ids, weights = run(logits, bias)
    for rows, offset in ((1, 0), (4, 0), (6, 0), (239, 0), (245, 0), (5, 4)):
        rc = launch(rows, logits.data_ptr() + offset, bias.data_ptr(), weights.data_ptr(),
                    ids.data_ptr(), torch.cuda.current_stream().cuda_stream)
        if rc != 1:
            raise AssertionError((rows, offset, rc))
    return run


def exact(expected, actual, context):
    ids, weights = actual
    ref_ids, ref_weights = expected
    if ids.dtype != torch.int64 or weights.dtype != torch.float32:
        raise TypeError((ids.dtype, weights.dtype))
    counts = torch.stack([(ids != ref_ids).sum(),
                          (weights.view(torch.int32) != ref_weights.view(torch.int32)).sum(),
                          (~weights.isfinite()).sum()]).tolist()
    if any(counts):
        raise AssertionError((context, dict(zip(("ids", "weight_bits", "nonfinite"), counts))))


def cases(rows):
    x = torch.randn(rows, 896, device="cuda")
    bias = torch.randn(896, device="cuda") * 0.05
    yield "normal", x, bias
    bias[::19] += 0.35
    yield "hot", x, bias
    bias.zero_()
    x[::4].zero_()  # all tied
    x[1::4].round_()  # ties above and across the cutoff
    x[2::4].mul_(24)  # saturated sigmoid
    x[3::4].fill_(-4)
    x[3::4, :15] = 3
    x[3::4, 15:18] = 1
    yield "ties", x, bias
    # One cover with exactly 32 candidates; alternating rows force fallback.
    x.fill_(-7)
    x[:, :64:4] = torch.linspace(2, 1, 16, device="cuda")
    cols = torch.arange(1, 25, device="cuda")
    cols = cols[cols % 4 != 0]
    x[:, cols[:16]] = torch.linspace(3, 4, 16, device="cuda")
    x[::2, cols[16]] = 4.1
    yield "cut32_33", x, bias
    # Equal biased scores, different uncorrected mixing weights.
    base = torch.linspace(-2, 2, 896, device="cuda")
    x.copy_(base.expand(rows, -1))
    x[::2, ::93] += 1.5
    yield "bias_cancel", x, 0.5 - base.sigmoid()


def check_edges(fused, rows):
    for name, logits, bias in cases(rows):
        exact(native(logits, bias), fused(logits, bias), (rows, name))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    torch.cuda.manual_seed(8831)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        fused = fused_kernel(args.library)
        for rows in range(5, 241, 5):
            check_edges(fused, rows)
    print("ROUTER7 buckets=48 cases=240 exact=1")


if __name__ == "__main__":
    main()
