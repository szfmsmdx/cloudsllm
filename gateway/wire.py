"""Little-endian CLM1 host protocol and incremental Kimi K3 text decoding."""

from array import array
import asyncio
import codecs
import struct
import sys


class ProtocolError(Exception):
    """A failed worker or malformed reply. The stream must be aborted."""


def pack_request(tokens, ids, limit, ignore_eos, temperature, top_p):
    encoded = [field.encode("utf-8") for field in ids]
    if len(encoded) != 3 or any(len(part) > 4096 for part in encoded):
        raise ValueError("Invalid request or session identifier")
    if not tokens or len(tokens) > 0xFFFFFFFF or not 0 < limit <= 0xFFFFFFFF:
        raise ValueError("Invalid prompt or generation length")
    header = struct.pack("<4s6I2f", b"CLM1", int(ignore_eos), limit, len(tokens),
                         *map(len, encoded), temperature, top_p)
    body = array("I", tokens)
    if body.itemsize != 4:
        raise RuntimeError("CLM1 requires 32-bit unsigned ints")
    if sys.byteorder != "little":
        body.byteswap()
    return b"".join([header, *encoded, body])


async def _exact(reader, size):
    try:
        return await reader.readexactly(size)
    except asyncio.IncompleteReadError as exc:
        raise ProtocolError("Worker closed a partial response") from exc


async def _header(reader):
    kind, count = struct.unpack("<II", await _exact(reader, 8))
    if kind == 3:
        # Consume bounded diagnostics, but never forward raw worker data to HTTP.
        if count <= 65536:
            await _exact(reader, count)
        raise ProtocolError("Worker rejected the request")
    return kind, count


async def read_metrics(reader):
    kind, count = await _header(reader)
    if kind != 4 or not 0 < count <= 8 * 1024 * 1024:
        raise ProtocolError("Invalid MET1 response")
    return await _exact(reader, count)


async def generate(reader, prompt_count, limit, ignore_eos):
    received = 0
    while True:
        kind, count = await _header(reader)
        if kind == 1 and 0 < count <= min(limit - received, 4096):
            received += count
            yield kind, struct.unpack(f"<{count}I", await _exact(reader, count * 4))
        elif kind == 2 and count == 4:
            usage = struct.unpack("<4I", await _exact(reader, 16))
            prompt, completion, cached, reason = usage
            if (prompt != prompt_count or not received or completion != received or cached > prompt
                    or reason > 1 or ((ignore_eos or reason == 0) and completion != limit)):
                raise ProtocolError("Invalid completion or usage counts")
            yield kind, usage
            return
        else:
            raise ProtocolError("Invalid CLM1 frame")


class ChannelDecoder:
    """Preserve token-byte boundaries. Only structural IDs can open/close XTML tags."""

    def __init__(self, special, decode_bytes):
        self.decode_bytes = decode_bytes
        self.special = set(special.values())
        self.open = special["<|open|>"]
        self.close = special["<|close|>"]
        self.sep = special["<|sep|>"]
        self.channel = "reasoning_content"  # Prompt ends inside the thinking channel.
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.tag = None
        self.opening = False

    def feed(self, tokens, final=False):
        pending = bytearray()
        for token in tokens:
            if token not in self.special:
                data = self.decode_bytes(token)
                if self.tag is None:
                    pending.extend(data)
                elif len(self.tag) < 64:
                    self.tag.extend(data)
                continue
            text = self.decoder.decode(pending, final=True)
            pending.clear()
            if text:
                yield self.channel, text
            if token in (self.open, self.close):
                self.tag = bytearray()
                self.opening = token == self.open
            elif token == self.sep and self.tag is not None:
                if self.tag == b"think" and self.opening:
                    self.channel = "reasoning_content"
                else:
                    self.channel = "content"
                self.tag = None
            else:
                self.tag = None
        text = self.decoder.decode(pending, final=final)
        if text:
            yield self.channel, text
