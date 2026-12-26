import json
from pathlib import Path
import struct
import tempfile
import unittest

from tools.weight_map import read_header


class WeightIndexTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "layer.safetensors"

    def read(self, offset=4, payload=8, name="scale", shape=(4,)):
        data = {"weight": dict(dtype="BF16", shape=[1, 2], data_offsets=[0, 4]),
                name: dict(dtype="U8", shape=shape, data_offsets=[offset, offset + 4])}
        encoded = json.dumps(data).encode("ascii")
        self.path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(payload))
        return list(read_header(self.path))

    def test_absolute_offsets(self):
        first, second = self.read()
        self.assertEqual(first[:3], ("weight", "BF16", [1, 2]))
        self.assertEqual(first[3] + 4, second[3])
        self.assertEqual(second[3] + second[4], self.path.stat().st_size)

    def test_invalid_ranges(self):
        for kwargs in (dict(offset=2), dict(offset=5), dict(payload=7),
                       dict(name="invalid name"), dict(shape=[2, 3])):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.read(**kwargs)
