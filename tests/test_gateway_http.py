"""Loopback-only HTTP integration tests using a strict Unix socket peer."""

import asyncio
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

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

    async def metrics(self):
        response = await self.client.get("/metrics")
        self.assertEqual(response.status, 200)
        data = {k.removeprefix("cloudsllm:gateway_"): float(v) for k, v in
                (line.split() for line in (await response.text()).splitlines())
                if k.startswith("cloudsllm:gateway_")}
        self.assertEqual(data["sent_total"], data["active"] + data["completed_total"]
                         + data["failed_total"] + data["cancelled_total"])
        for outcome in ("failed", "cancelled"):
            self.assertEqual(data[outcome + "_total"], sum(v for k, v in data.items()
                             if k.startswith(outcome + "_by_stage_total{")))
        return data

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
            if keys.startswith(b"empty"):
                # Two control IDs and valid usage, but no visible assistant data.
                writer.write(struct.pack("<10I", 1, 2, 1, 3, 2, 4, 2, 2, 1, 0))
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
        mid = await self.metrics()
        self.assertEqual((mid["sent_total"], mid["active"], mid["visible_ttft_seconds_count"],
                          mid["backend_completed_total"], mid["completed_total"]), (1, 1, 1, 0, 0))
        self.assertGreater(mid["visible_ttft_seconds_sum"], 0)
        self.unblock.set()
        tail = (await response.read()).splitlines()
        self.assertIn(b"data: [DONE]", tail)
        events = [json.loads(s[6:]) for s in tail if s.startswith(b"data: {")]
        self.assertEqual(events[-1]["usage"]["prompt_tokens_details"]["cached_tokens"], 1)
        self.assertEqual(events[-1]["usage"]["completion_tokens"], 2)
        magic, header, ids, tokens = self.last_request
        self.assertEqual((magic, header[:3], ids), (b"CLM1", (1, 2, 2), b"rsp"))
        self.assertEqual(struct.unpack("<2I", tokens), (14, 15))
        end = await self.metrics()
        self.assertEqual((end["backend_completed_total"], end["completed_total"], end["active"],
                          end["visible_ttft_seconds_count"]), (1, 1, 0, 1))
        self.assertEqual((end["prompt_tokens_total"], end["completion_tokens_total"],
                          end["cached_tokens_total"]), (2, 2, 1))

    async def test_disconnect_releases_worker_socket(self):
        response = await self.client.post("/v1/chat/completions", json=self.payload,
                                          headers={"X-Request-ID": "cancel"})
        await response.content.readline()
        response.close()
        await asyncio.wait_for(self.cancelled.wait(), 2)
        data = await self.metrics()
        self.assertEqual(data['cancelled_by_stage_total{stage="backend"}'], 1)
        self.assertEqual(data["visible_ttft_seconds_count"], 1)
        self.assertEqual(data["completion_tokens_total"], 0)

    async def test_backend_eof_and_invalid_input_are_errors(self):
        response = await self.client.post("/v1/chat/completions", json=self.payload,
                                          headers={"X-Request-ID": "eof"})
        self.assertEqual(response.status, 502)
        self.payload["messages"][0]["content"] = [{"type": "image_url"}]
        response = await self.client.post("/v1/chat/completions", json=self.payload)
        self.assertEqual(response.status, 400)
        data = await self.metrics()
        self.assertEqual(data["sent_total"], 2)
        for stage in ("encode", "backend"):
            self.assertEqual(data[f'failed_by_stage_total{{stage="{stage}"}}'], 1)

    async def test_control_only_preserves_usage_without_fabricating_a_delta(self):
        response = await self.client.post("/v1/chat/completions", json=self.payload,
                                          headers={"X-Request-ID": "empty"})
        self.assertEqual(response.status, 200)
        events = [s[6:] for s in (await response.text()).splitlines() if s.startswith("data: ")]
        self.assertEqual(len(events), 3)
        self.assertEqual(json.loads(events[0])["choices"][0]["delta"], {})
        self.assertEqual(json.loads(events[1])["usage"]["completion_tokens"], 2)
        self.assertEqual(events[2], "[DONE]")
        data = await self.metrics()
        self.assertEqual(data["backend_completed_total"], 1)
        self.assertEqual(data['failed_by_stage_total{stage="decode"}'], 1)
        for key in ("completed_total", "visible_ttft_seconds_count", "completion_tokens_total"):
            self.assertEqual(data[key], 0)

    async def test_read_rejection_and_cancellation(self):
        from aiohttp import web
        from aiohttp.test_utils import make_mocked_request

        request = make_mocked_request("POST", "/v1/chat/completions")
        with patch.object(request, "read", side_effect=web.HTTPRequestEntityTooLarge(
                max_size=1, actual_size=2)), self.assertRaises(web.HTTPRequestEntityTooLarge):
            await self.gateway.chat(request)
        with patch.object(request, "read", side_effect=asyncio.CancelledError), \
                self.assertRaises(asyncio.CancelledError):
            await self.gateway.chat(request)
        data = await self.metrics()
        self.assertEqual(data['failed_by_stage_total{stage="read"}'], 1)
        self.assertEqual(data['cancelled_by_stage_total{stage="read"}'], 1)

    async def test_cancel_tokenization_and_disconnect_at_http_eof(self):
        from aiohttp.test_utils import make_mocked_request
        request = make_mocked_request("POST", "/v1/chat/completions")
        with patch.object(request, "read", return_value=json.dumps(self.payload).encode()), \
                patch("gateway.server.asyncio.to_thread", side_effect=asyncio.CancelledError), \
                self.assertRaises(asyncio.CancelledError):
            await self.gateway.chat(request)
        self.unblock.set()
        response = AsyncMock(prepared=True)
        response.write_eof.side_effect = ConnectionResetError()
        with patch.object(request, "read", return_value=json.dumps(self.payload).encode()), \
                patch("gateway.server.web.StreamResponse", return_value=response):
            await self.gateway.chat(request)
        data = await self.metrics()
        self.assertEqual(data['cancelled_by_stage_total{stage="encode"}'], 1)
        self.assertEqual(data['cancelled_by_stage_total{stage="write"}'], 1)
        self.assertEqual((data["backend_completed_total"], data["completed_total"],
                          data["completion_tokens_total"]), (1, 0, 0))

    async def test_metrics_pass_through(self):
        response = await self.client.get("/metrics")
        self.assertIn("cloudsllm:queue_depth 0", await response.text())
        self.assertEqual((await self.metrics())["sent_total"], 0)

    async def test_56_mixed_requests_close_during_and_after_streaming(self):
        async def post(i):
            label = ("good", "eof", "empty", "invalid")[i % 4]
            body = self.payload if label != "invalid" else {}
            response = await self.client.post("/v1/chat/completions", json=body,
                                              headers={"X-Request-ID": f"{label}-{i}"})
            self.assertEqual(response.status, {"good": 200, "empty": 200, "invalid": 400}.get(label, 502))
            return response

        responses = await asyncio.gather(*(post(i) for i in range(56)))
        try:
            mid = await self.metrics()
            self.assertEqual((mid["sent_total"], mid["active"], mid["failed_total"],
                              mid["completed_total"]), (56, 14, 42, 0))
            self.assertEqual(mid["backend_completed_total"], 14)
        finally:
            self.unblock.set()
            await asyncio.gather(*(r.read() for r in responses))
        end = await self.metrics()
        self.assertEqual((end["active"], end["completed_total"], end["backend_completed_total"],
                          end["completion_tokens_total"]), (0, 14, 28, 28))

    async def test_gateway_counts_survive_metrics_outage(self):
        self.gateway.path += ".missing"
        response = await self.client.post("/v1/chat/completions", json=self.payload)
        self.assertEqual(response.status, 502)
        response = await self.client.get("/metrics")
        self.assertEqual(response.status, 503)
        text = await response.text()
        self.assertIn("cloudsllm:gateway_sent_total 1\n", text)
        self.assertIn("cloudsllm:gateway_failed_total 1\n", text)
        self.assertNotIn("cloudsllm:queue_depth", text)

    async def test_timeout_aborts_unix_connection(self):
        self.gateway.timeout = 0.1
        response = await self.client.post("/v1/chat/completions", json=self.payload,
                                          headers={"X-Request-ID": "stall"})
        self.assertEqual(response.status, 504)
        await asyncio.wait_for(self.cancelled.wait(), 2)
        self.assertEqual((await self.metrics())['failed_by_stage_total{stage="backend"}'], 1)
