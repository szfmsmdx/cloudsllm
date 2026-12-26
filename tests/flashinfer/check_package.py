"""Offline packaging tests using wheel metadata fixtures and no actual libraries."""
import base64
import hashlib
from importlib import metadata
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import prepare_flashinfer as fi


class PackageTest(unittest.TestCase):
    def wheel(self, name, version, paths):
        dist = self.root / f"{name}-{version}.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n")
        entries = []
        for key in paths:
            path = self.root / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"abc")
            digest = base64.urlsafe_b64encode(hashlib.sha256(b"abc").digest()).decode().rstrip("=")
            entries.append(f"{key},sha256={digest},3\n")
        (dist / "RECORD").write_text("".join(entries))
        self.dists[name] = metadata.Distribution.at(dist)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.out = self.root / "build" / "package"
        self.dists = {}
        self.wheel("apache-tvm-ffi", "0.1.11", ["tvm_ffi/lib/libtvm_ffi.so", "tvm_ffi/include/api.h"])
        self.wheel("flashinfer-cubin", "0.7.2", ["cubins" / fi.BMM / "checksums.txt"])
        self.wheel("flashinfer-jit-cache-sm103a", "0.7.2+cu130", [fi.MOE, fi.QUANT])
        for mock in (patch.object(metadata, "distribution", self.dists.__getitem__),
                     patch.object(fi, "MANIFEST_SHA", hashlib.sha256(b"abc").hexdigest())):
            mock.start()
            self.addCleanup(mock.stop)

    def test_offline(self):
        self.assertFalse(fi.prepare(self.out)["custom_moe"])
        self.assertEqual((self.out / fi.MOE).resolve(), self.root / fi.MOE)
        self.assertEqual((self.out / "cubins" / fi.BMM / "checksums.txt").read_bytes(), b"abc")
        with self.assertRaises(FileExistsError):
            fi.prepare(self.out)

    def test_unexpected_build(self):
        binary = self.root / fi.MOE
        binary.write_bytes(b"new")
        for args in [(), (binary,), (binary, "0"*64)]:
            with self.assertRaises(ValueError):
                fi.prepare(self.out, *args)
            self.assertFalse(self.out.exists())
        self.assertTrue(fi.prepare(self.out, binary, hashlib.sha256(b"new").hexdigest())["custom_moe"])
        self.assertFalse((self.out / fi.QUANT).exists())

    def test_version_and_manifest(self):
        with self.assertRaises(ValueError):
            fi.wheel("flashinfer-cubin", "0.7.1")
        with patch.object(fi, "MANIFEST_SHA", "0"*64), self.assertRaises(ValueError):
            fi.prepare(self.out)


if __name__ == "__main__":
    unittest.main()
