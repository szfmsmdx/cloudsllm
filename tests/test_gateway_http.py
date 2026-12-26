"""Loopback-only HTTP integration tests using a strict Unix socket peer."""

import asyncio
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest

HTTP_DEPS = all(importlib.util.find_spec(x) for x in ("aiohttp", "orjson"))


class TextTokenizer:
    special_tokens = {"<|open|>": 1, "<|close|>": 2, "<|sep|>": 3}
    model = None

    def __init__(self):
        self.model = self

    @staticmethod
    def decode_single_token_bytes(token):
        return {9: b"four", 10: b"!"}[token]

    @staticmethod
    def apply_chat_template(messages, *, tokenize, add_generation_prompt, thinking):
        if not (tokenize and add_generation_prompt and thinking):
            raise ValueError("Wrong template flags")
        return [14, 15]


@unittest.skipUnless(HTTP_DEPS, "Install gateway/requirements.txt for HTTP tests")
class GatewayHTTPTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from aiohttp.test_utils import TestClient, TestServer
        from gateway.server import Gateway

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = str(Path(temp.name) / "test.sock")
        self.unblock = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.peer = await asyncio.start_unix_server(self.respond, path)
        self.addAsyncCleanup(self.close_peer)
        self.gateway = Gateway(TextTokenizer(), "fixture", path)
        self.client = TestClient(TestServer(self.gateway.app()))
        self.addAsyncCleanup(self.client.close)
        await self.client.start_server()
        self.payload = {
            "model": "fixture", "messages": [{"role": "user", "content": "2+2"}],
            "max_completion_tokens": 2, "stream": True, "ignore_eos": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"thinking": True},
            "temperature": 1, "top_p": 0.95,
        }

    async def close_peer(self):
        self.unblock.set()
        self.peer.close()
        await self.peer.wait_closed()

    async def respond(self, reader, writer):
        try:
            magic = await reader.readexactly(4)
            if magic == b"MET1":
                data = b"cloudsllm:queue_depth 0\n"
                writer.write(struct.pack("<II", 4, len(data)) + data)
                return
            header = struct.unpack("<6I2f", await reader.readexactly(32))
            size = sum(header[3:6])
            keys = await reader.readexactly(size)
            tokens = await reader.readexactly(4 * header[2])
            self.last_request = magic, header, keys, tokens
            if keys.startswith(b"eof"):
                return
            if keys.startswith(b"stall"):
                if not await reader.read(1):
                    self.cancelled.set()
                return
            writer.write(struct.pack("<III", 1, 1, 9))
            await writer.drain()
            if keys.startswith(b"cancel"):
                if not await reader.read(1):
                    self.cancelled.set()
                return
            await self.unblock.wait()
            writer.write(struct.pack("<9I", 1, 1, 10, 2, 4, 2, 2, 1, 0))
        finally:
            writer.close()

    async def test_stream_without_waiting_for_finish(self):
        headers = {"X-Request-ID": "r", "X-Dynamo-Session-ID": "s", "X-Dynamo-Parent-Session-ID": "p"}
        response = await self.client.post("/v1/chat/completions", json=self.payload, headers=headers)
        self.assertEqual(response.status, 200)
        line = await asyncio.wait_for(response.content.readline(), 2)
        first = json.loads(line[6:])
        self.assertEqual(first["choices"][0]["delta"]["reasoning_content"], "four")
        self.unblock.set()
        tail = (await response.read()).splitlines()
        self.assertIn(b"data: [DONE]", tail)
        events = [json.loads(s[6:]) for s in tail if s.startswith(b"data: {")]
        self.assertEqual(events[-1]["usage"]["prompt_tokens_details"]["cached_tokens"], 1)
        self.assertEqual(events[-1]["usage"]["completion_tokens"], 2)
        magic, header, ids, tokens = self.last_request
        self.assertEqual((magic, header[:3], ids), (b"CLM1", (1, 2, 2), b"rsp"))
        self.assertEqual(struct.unpack("<2I", tokens), (14, 15))

    async def test_disconnect_releases_worker_socket(self):
        response = await self.client.post("/v1/chat/completions", json=self.payload,
                                          headers={"X-Request-ID": "cancel"})
        await response.content.readline()
        response.close()
        await asyncio.wait_for(self.cancelled.wait(), 2)

    async def test_backend_eof_and_invalid_input_are_errors(self):
        response = await self.client.post("/v1/chat/completions", json=self.payload,
                                          headers={"X-Request-ID": "eof"})
        self.assertEqual(response.status, 502)
        self.payload["messages"][0]["content"] = [{"type": "image_url"}]
        response = await self.client.post("/v1/chat/completions", json=self.payload)
        self.assertEqual(response.status, 400)

    async def test_metrics_pass_through(self):
        response = await self.client.get("/metrics")
        self.assertIn("cloudsllm:queue_depth 0", await response.text())

    async def test_timeout_aborts_unix_connection(self):
        self.gateway.timeout = 0.1
        response = await self.client.post("/v1/chat/completions", json=self.payload,
                                          headers={"X-Request-ID": "stall"})
        self.assertEqual(response.status, 504)
        await asyncio.wait_for(self.cancelled.wait(), 2)
