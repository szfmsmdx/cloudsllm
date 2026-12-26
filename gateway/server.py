"""Loopback HTTP adapter for the pinned AgentX text replay. Python 3.11+."""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import hashlib
import os
from pathlib import Path
import socket
import time
import uuid

from aiohttp import web
import orjson

from .wire import ChannelDecoder, ProtocolError, generate, pack_request, read_metrics


ROOT = Path(__file__).resolve().parents[1]
STAGES = ("read", "encode", "backend", "decode", "write")


class Progress:
    __slots__ = ("start", "stage")

    def __init__(self):
        self.start = time.monotonic()
        self.stage = "read"


def load_tokenizer(model_dir):
    # The checkpoint ships its own Python tokenizer. Check its local code and
    # vocab against the pinned manifest before loading any custom class.
    hashes = (ROOT / "benchmarks/snapshots.sha256").read_text().splitlines()
    for line in hashes:
        digest, key = line.split()
        if key.startswith("model/") and not key.endswith(".safetensors"):
            file = model_dir / key.removeprefix("model/")
            if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Tokenizer snapshot mismatch: {file.name}")
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=True)


@asynccontextmanager
async def exchange(path, payload):
    reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(path), timeout=5)
    try:
        writer.write(payload)
        await writer.drain()
        yield reader
    finally:
        # One request per connection. Do not let queued prompt bytes continue
        # uploading after a disconnect, cancellation, timeout or worker error.
        writer.transport.abort()


def sse(data):
    return b"data: " + orjson.dumps(data) + b"\n\n"


class Gateway:
    def __init__(self, tokenizer, model, path, timeout=7200):
        self.tokenizer = tokenizer
        self.model = model
        self.path = path
        self.timeout = timeout
        # Only the event loop updates counters. The tokenizer thread never touches them.
        self.sent = self.active = self.completed = self.backend_completed = 0
        self.failed = dict.fromkeys(STAGES, 0)
        self.cancelled = dict.fromkeys(STAGES, 0)
        self.visible = self.prompt_tokens = self.completion_tokens = self.cached_tokens = 0
        self.visible_seconds = 0.0

    def app(self):
        app = web.Application(client_max_size=256 * 1024 * 1024)
        app.router.add_post("/v1/chat/completions", self.chat)
        app.router.add_get("/v1/models", self.models)
        app.router.add_get("/metrics", self.metrics)
        return app

    async def models(self, request):
        return web.json_response({"object": "list", "data": [{"object": "model", "id": self.model}]})

    async def metrics(self, request):
        try:
            async with asyncio.timeout(5), exchange(self.path, b"MET1") as reader:
                engine = await read_metrics(reader)
        except (OSError, ProtocolError):
            # Keep the local counters readable for diagnosis, with an explicit
            # HTTP error so scrapers never treat a partial snapshot as complete.
            engine = b""
        local = (
            f"cloudsllm:gateway_sent_total {self.sent}\n"
            f"cloudsllm:gateway_active {self.active}\n"
            f"cloudsllm:gateway_completed_total {self.completed}\n"
            f"cloudsllm:gateway_backend_completed_total {self.backend_completed}\n"
            f"cloudsllm:gateway_visible_ttft_seconds_count {self.visible}\n"
            f"cloudsllm:gateway_visible_ttft_seconds_sum {self.visible_seconds}\n"
            f"cloudsllm:gateway_prompt_tokens_total {self.prompt_tokens}\n"
            f"cloudsllm:gateway_completion_tokens_total {self.completion_tokens}\n"
            f"cloudsllm:gateway_cached_tokens_total {self.cached_tokens}\n"
        )
        for outcome, counts in (("failed", self.failed), ("cancelled", self.cancelled)):
            local += f"cloudsllm:gateway_{outcome}_total {sum(counts.values())}\n"
            for stage, count in counts.items():
                local += f'cloudsllm:gateway_{outcome}_by_stage_total{{stage="{stage}"}} {count}\n'
        return web.Response(status=200 if engine else 503, body=local.encode() + engine,
                            headers={"Content-Type": "text/plain; version=0.0.4; charset=utf-8"})

    def encode(self, raw, ids):
        body = orjson.loads(raw)
        if not isinstance(body, dict) or body.get("model") != self.model:
            raise ValueError("Unknown model")
        if (body.get("stream") is not True or body.get("n", 1) != 1 or
                body.get("stream_options", {}).get("include_usage") is not True or
                body.get("chat_template_kwargs") != {"thinking": True}):
            raise ValueError("Expected streaming AgentX thinking request")
        supported = {"model", "messages", "n", "max_tokens", "max_completion_tokens", "temperature",
                     "top_p", "ignore_eos", "stream", "stream_options", "chat_template_kwargs"}
        if set(body) - supported or ("max_completion_tokens" in body and "max_tokens" in body):
            raise ValueError("Unsupported generation options")
        limit = body.get("max_completion_tokens", body.get("max_tokens"))
        ignore = body["ignore_eos"]
        temperature, top_p = body["temperature"], body["top_p"]
        if (type(limit) is not int or not 0 < limit <= 0xFFFFFFFF or type(ignore) is not bool
                or type(temperature) not in (int, float) or not 0 <= temperature <= 2
                or type(top_p) not in (int, float) or not 0 < top_p <= 1):
            raise ValueError("Invalid generation parameters")
        messages = body["messages"]
        if not isinstance(messages, list) or not messages:
            raise ValueError("Missing messages")
        for msg in messages:
            if (not isinstance(msg, dict) or msg.get("role") not in ("system", "user", "assistant")
                    or not isinstance(msg.get("content"), str)):
                raise ValueError("Only Weka text messages are supported")
        tokens = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, thinking=True
        )
        payload = pack_request(tokens, ids, limit, ignore, temperature, top_p)
        return payload, len(tokens), limit, ignore

    async def chat(self, request):
        progress = Progress()
        self.sent += 1
        self.active += 1
        response = None
        try:
            headers = request.headers
            rid = headers.get("X-Request-ID") or uuid.uuid4().hex
            session = headers.get("X-Dynamo-Session-ID") or headers.get("X-Correlation-ID", "")
            ids = rid, session, headers.get("X-Dynamo-Parent-Session-ID", "")
            raw = await request.read()
            progress.stage = "encode"
            try:
                params = await asyncio.to_thread(self.encode, raw, ids)
            except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
                raise web.HTTPBadRequest(text="Invalid AgentX request")
            response = web.StreamResponse(headers={
                "Content-Type": "text/event-stream", "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no", "X-Request-ID": rid,
            })
            async with asyncio.timeout(self.timeout):
                usage, visible = await self.stream(request, response, rid, progress, *params)
            if not visible:
                self.failed["decode"] += 1
                return response
            prompt, completion, cached, _ = usage
            self.completed += 1
            self.prompt_tokens += prompt
            self.completion_tokens += completion
            self.cached_tokens += cached
            return response
        except asyncio.CancelledError:
            self.cancelled[progress.stage] += 1
            raise
        except Exception as exc:
            # A reset on the Unix socket is a backend failure. A reset while
            # reading or writing HTTP is a client disconnect.
            disconnected = isinstance(exc, ConnectionError) and progress.stage in ("read", "write")
            counts = self.cancelled if disconnected else self.failed
            counts[progress.stage] += 1
            if response is None:
                raise
            if response.prepared:
                if request.transport:
                    request.transport.abort()
                return response
            if isinstance(exc, TimeoutError):
                raise web.HTTPGatewayTimeout(text="Engine deadline exceeded")
            if not isinstance(exc, (ProtocolError, OSError, KeyError, OverflowError)):
                raise
            raise web.HTTPBadGateway(text="Engine did not complete the request")
        finally:
            self.active -= 1

    async def stream(self, request, response, rid, progress, payload, prompt_count, limit, ignore):
        progress.stage = "decode"
        decoder = ChannelDecoder(self.tokenizer.special_tokens, self.tokenizer.model.decode_single_token_bytes)
        envelope = {"object": "chat.completion.chunk", "id": "chatcmpl-" + rid,
                    "created": int(time.time()), "model": self.model}
        visible = False
        progress.stage = "backend"
        async with exchange(self.path, payload) as reader:
            async for kind, words in generate(reader, prompt_count, limit, ignore):
                if kind == 2:
                    self.backend_completed += 1  # Validated CLM1 terminal frame.
                progress.stage = "decode"
                for field, text in decoder.feed(words if kind == 1 else (), final=kind == 2):
                    delta = {field: text}
                    progress.stage = "write"
                    if not visible:
                        await response.prepare(request)
                        delta["role"] = "assistant"
                    choice = {"index": 0, "delta": delta, "finish_reason": None}
                    await response.write(sse(dict(envelope, choices=[choice])))
                    if not visible:
                        self.visible += 1
                        self.visible_seconds += time.monotonic() - progress.start
                        visible = True
                    progress.stage = "decode"
                if kind == 2:
                    # A one-token request may end inside an XTML tag.
                    # Finish the transport normally and report actual usage,
                    # but never synthesize visible content for such a request.
                    if not visible:
                        progress.stage = "write"
                        await response.prepare(request)
                    prompt, completion, cached, reason = words
                    end = {"index": 0, "delta": {}, "finish_reason": ("length", "stop")[reason]}
                    usage = {"prompt_tokens": prompt, "completion_tokens": completion,
                             "total_tokens": prompt + completion,
                             "prompt_tokens_details": {"cached_tokens": cached}}
                    progress.stage = "write"
                    await response.write(sse(dict(envelope, choices=[end])) +
                                         sse(dict(envelope, choices=[], usage=usage)) + b"data: [DONE]\n\n")
                    await response.write_eof()
                progress.stage = "backend"
        return words, visible  # generate() only ends normally after one validated terminal frame.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--socket", default="/tmp/cloudsllm.sock")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--metrics-port", type=int, default=7500)
    parser.add_argument("--tokenizer-threads", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=7200)
    args = parser.parse_args()
    model = orjson.loads((ROOT / "benchmarks/agentx.json").read_bytes())["model"]["id"]
    gateway = Gateway(load_tokenizer(args.model_dir), model, args.socket, args.timeout)
    app = gateway.app()

    async def configure(app):
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(args.tokenizer_threads))

    app.on_startup.append(configure)
    sockets = [socket.create_server(("127.0.0.1", port)) for port in {args.port, args.metrics_port}]
    web.run_app(app, sock=sockets, access_log=None, handler_cancellation=True)


if __name__ == "__main__":
    main()
