"""Check local wheels and link the FlashInfer 0.7.2 provider for SM103a. Offline."""
import argparse
import base64
import hashlib
from importlib import metadata
import json
from pathlib import Path
import tempfile

MOE = "fused_moe_trtllm_sm100.so"
QUANT = "mxfp8_quantization_sm100.so"
# Public FlashInfer v0.7.2 artifact manifest, flashinfer/artifacts.py.
BMM = Path("35cb99413a3ebce2e87a03fc04196e528e22c8d5/batched_gemm-fdba669-7e3d0a6")
MANIFEST_SHA = "66b467a012dcefadbb56c993796397d81d2768a70b3dcd6235fe9e125b07971f"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.digest()


def wheel(name, version):
    distribution = metadata.distribution(name)
    if distribution.version != version or not distribution.files:
        raise ValueError(f"Expected {name}=={version} with wheel metadata")
    return distribution.files


def checked(records, suffix):
    tail = Path(suffix).parts
    matches = [r for r in records if r.parts[-len(tail):] == tail]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one entry for {suffix}")
    entry = matches[0]
    if entry.is_absolute() or ".." in entry.parts or not entry.hash or entry.hash.mode != "sha256":
        raise ValueError(f"Invalid RECORD entry for {entry}")
    path = Path(entry.locate()).resolve(strict=True)
    value = digest(path)
    if entry.hash.value != base64.urlsafe_b64encode(value).decode().rstrip("="):
        raise ValueError(f"{entry} differs from its wheel RECORD")
    return path, value.hex()


def prepare(output, custom_moe=None, sha256=None):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory, {output} already exists")
    if (custom_moe is None) != (sha256 is None):
        raise ValueError("Provide --custom-moe and --sha256 together")
    links, hashes = {}, {}
    tvm = wheel("apache-tvm-ffi", "0.1.11")
    lib, hashes["libtvm_ffi.so"] = checked(tvm, "tvm_ffi/lib/libtvm_ffi.so")
    headers = [r for r in tvm if r.parts[:2] == ("tvm_ffi", "include")]
    if not headers:
        raise ValueError("Missing TVM FFI headers")
    for header in headers:
        checked(headers, header)
    links["tvm_ffi"] = lib.parent.parent
    cubins = wheel("flashinfer-cubin", "0.7.2")
    manifest, hashes["checksums.txt"] = checked(cubins, BMM / "checksums.txt")
    if hashes["checksums.txt"] != MANIFEST_SHA:
        raise ValueError("Unexpected batched GEMM manifest")
    root = manifest.parents[len(BMM.parts)]
    if root / BMM / "checksums.txt" != manifest:
        raise ValueError("Unexpected cubin directory layout")
    links["cubins"] = root
    if custom_moe is None:
        provider = wheel("flashinfer-jit-cache-sm103a", "0.7.2+cu130")
        for key in (MOE, QUANT):
            links[key], hashes[key] = checked(provider, key)
    else:
        links[MOE] = custom_moe.resolve(strict=True)
        hashes[MOE] = digest(links[MOE]).hex()
        if hashes[MOE] != sha256:
            raise ValueError("Custom MoE SHA-256 mismatch")
    record = {"custom_moe": custom_moe is not None, "sha256": hashes}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        staged = Path(work) / "package"
        staged.mkdir(mode=0o700)
        for name, path in links.items():
            (staged / name).symlink_to(path)
        (staged / "provider.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        staged.rename(output)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for local links")
    parser.add_argument("--custom-moe", type=Path, help="alternate MoE DSO without the quantization DSO")
    parser.add_argument("--sha256", help="independently trusted SHA-256 of --custom-moe")
    args = parser.parse_args()
    try:
        print(json.dumps(prepare(args.output, args.custom_moe, args.sha256), sort_keys=True))
    except (metadata.PackageNotFoundError, ValueError, OSError) as error:
        parser.error(str(error))
