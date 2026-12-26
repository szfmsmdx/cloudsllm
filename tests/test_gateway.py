"""Exercise the binary boundary with synthetic token IDs only."""
import asyncio
import struct
import unittest

from gateway.wire import ChannelDecoder, ProtocolError, generate, pack_request, read_metrics


def packet(kind, *words):
    return struct.pack(f"<II{len(words)}I", kind, len(words), *words)


def reader(data):
    stream = asyncio.StreamReader()
    stream.feed_data(data)
    stream.feed_eof()
    return stream


class GatewayWireTest(unittest.IsolatedAsyncioTestCase):
    def test_packed_request(self):
        message = pack_request([10, 34], ("req", "session", "父"), 5, True, 1.0, 0.95)
        header = struct.unpack_from("<4s6I2f", message)
        self.assertEqual(header[:8], (b"CLM1", 1, 5, 2, 3, 7, 3, 1.0))
        self.assertAlmostEqual(header[-1], 0.95)
        self.assertEqual(message[36:], "reqsession父".encode() + struct.pack("<II", 10, 34))

    def test_utf8_and_structural_tags_across_frames(self):
        special = {"<|open|>": 1, "<|close|>": 2, "<|sep|>": 3, "<|end_of_msg|>": 4}
        pieces = {5: b"\xe4", 6: b"\xb8\xad", 7: b"think", 8: b"response", 9: b"42"}
        decoder = ChannelDecoder(special, pieces.__getitem__)
        self.assertEqual(list(decoder.feed([5])), [])
        self.assertEqual(list(decoder.feed([6, 2, 7])), [("reasoning_content", "中")])
        self.assertEqual(list(decoder.feed([3, 1, 8, 3, 9, 4])), [("content", "42")])
        self.assertEqual(list(decoder.feed([5], final=True)), [("content", "\ufffd")])

    async def test_real_tokens_precede_completion(self):
        source = asyncio.StreamReader()
        source.feed_data(packet(1, 5, 6))
        events = generate(source, 8, 2, True)
        self.assertEqual(await asyncio.wait_for(events.__anext__(), 0.3), (1, (5, 6)))
        source.feed_data(packet(2, 8, 2, 6, 0))
        self.assertEqual(await events.__anext__(), (2, (8, 2, 6, 0)))
        with self.assertRaises(StopAsyncIteration):
            await events.__anext__()

    async def test_fail_closed_on_truncation_and_accounting_errors(self):
        tokens = packet(1, 8, 9)
        cases = [
            b"", tokens, tokens[:-1], packet(1), packet(1, 1, 2, 3),
            tokens + packet(2, 8, 1, 0, 0), tokens + packet(2, 8, 2, 9, 0),
            tokens + packet(2, 9, 2, 0, 0), tokens + packet(2, 8, 2, 0, 3),
            packet(1, 1) + packet(2, 8, 1, 0, 1), packet(4, 0),
            struct.pack("<II", 3, 4) + b"fail", struct.pack("<II", 1, 2**32 - 1),
        ]
        for value in cases:
            with self.subTest(frame=value), self.assertRaises(ProtocolError):
                async for _ in generate(reader(value), 8, 2, True):
                    pass

    async def test_metrics_are_length_delimited(self):
        payload = b"cloudsllm:verified_total 3\n"
        self.assertEqual(await read_metrics(reader(struct.pack("<II", 4, len(payload)) + payload)), payload)
        with self.assertRaises(ProtocolError):
            await read_metrics(reader(struct.pack("<II", 4, 40) + payload))
