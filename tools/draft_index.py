"""Write the text index for the project's pinned Kimi DFlash2 checkpoint."""
import argparse
from pathlib import Path
import tempfile

if __package__:
    from .inspect_model import MANIFEST, read_checked
    from .weight_map import read_header
else:
    from inspect_model import MANIFEST, read_checked
    from weight_map import read_header


def build(directory, output):
    hashes = {key: digest for digest, key in (line.split() for line in MANIFEST.read_text().splitlines())}
    read_checked(directory / "config.json", hashes["draft/config.json"])
    shard = directory / "model.safetensors"
    count = size = 0
    names = set()
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "draft"
        with path.open("w", encoding="ascii") as fd:
            for key, dtype, shape, offset, length in read_header(shard):
                if key in names or dtype != "BF16":
                    raise ValueError(f"Invalid draft tensor {key}")
                names.add(key)
                print(shard.name, key, dtype, offset, length, *shape, file=fd)
                size += length
                count += 1
        if count != 86 or size != 2 * 2784811008:
            raise ValueError("Expected all 86 BF16 tensors in Kimi DFlash2")
        path.replace(output)
    print(f"Indexed {count} draft tensors, {size} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("draft", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.draft, args.out)
