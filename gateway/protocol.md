# AgentX text gateway

The Python process renders the original Kimi chat template, forwards a single
request per Unix stream and translates committed token IDs to streaming OpenAI
chat chunks. The C++ process owns scheduling, KV state, generation, sampling and
usage accounting. The gateway has no inference fallback.

## Start

Use Python 3.11+ and a local checkpoint matching `benchmarks/snapshots.sha256`.
The tokenizer loads custom Python from that snapshot after verifying the pinned
files. It runs offline. The runtime should listen on a Unix socket owned by the
same user, in a directory with restricted access.

```sh
python3 -m pip install -r gateway/requirements.txt
python3 -m unittest discover -s tests -p 'test_gateway*.py'
python3 -m gateway.server --model-dir "$MODEL_DIR" --socket "$RUNTIME_SOCKET"
```

Both loopback listeners serve the same routes. Port 8000 receives chat requests
and port 7500 provides a second scrape target for the existing replay command.
Use `--metrics-port 8000` for one listener. Avoid summing the same counter
across these two URLs.

## HTTP scope

`POST /v1/chat/completions` accepts the pinned model and a text-only Weka
message history. Requests must specify `stream=true`,
`stream_options.include_usage=true`, `chat_template_kwargs.thinking=true`,
`ignore_eos`, `temperature`, `top_p` and one output limit. AgentX 1.0.14 uses
`max_completion_tokens`. The gateway also accepts the legacy `max_tokens`.
Use one sample. Image, video, external tools and non-streaming requests are
outside this benchmark endpoint.

The response is SSE. Each token frame emits the available UTF-8 text immediately,
buffering only incomplete characters and XTML control sequences. Reasoning uses
`delta.reasoning_content`. Answer text uses `delta.content`. The terminal usage
includes `prompt_tokens_details.cached_tokens`, even when zero. Incomplete
or malformed worker frames abort the stream. A valid generation containing
only control IDs ends with an empty finish delta, its real usage and `[DONE]`.
It emits no assistant content and counts as a failed response.

`GET /v1/models` lists the configured model. `GET /metrics` reads the engine's
Prometheus snapshot and adds gateway counters. If the worker cannot supply
metrics, HTTP 503 carries only the gateway counters.

## Request accounting

The counters below share the `cloudsllm:gateway_` prefix and cover the lifetime
of one gateway process. Only requests entering the chat POST handler count.
Requests rejected before dispatch or lost in transit require client evidence.
At each gateway snapshot the following identity holds.

```text
sent_total = active + completed_total + failed_total + cancelled_total
```

- `active` includes body upload, tokenization, backend work and HTTP streaming.
  `failed_by_stage_total` and `cancelled_by_stage_total` each sum to their
  corresponding total. Each terminal error has one `stage` label from
  `read`, `encode`, `backend`, `decode` or `write`. Client disconnects and
  cancelled handlers count as cancellations. Worker resets and deadlines
  count as failures.
- `backend_completed_total` counts validated CLM1 terminal frames. A stream of
  only structural IDs reaches this point and then counts as a decode failure.
- `visible_ttft_seconds_sum` and `visible_ttft_seconds_count` measure time
  from handler entry through the first successful HTTP write containing text
  in either channel. They include streams that later fail or get cancelled.
- `completed_total` requires text followed by successful usage, `[DONE]` and EOF writes.
  Only those streams contribute to `prompt_tokens_total`, `cached_tokens_total`
  and `completion_tokens_total`. The latter includes generated structural IDs.

HTTP writes cannot confirm receipt by the client. Use the AgentX profiling
phase logs and request exports for the acceptance rate, TTFT and throughput.
The engine and gateway snapshots are sampled separately.

## CLM1 binary contract

Use little-endian unsigned 32-bit words and IEEE-754 binary32 floats. Count
UTF-8 bytes, with no string terminator or padding. Read exactly each advertised
size and handle partial socket reads. A connection carries one request.

| Byte offset | Type | Request field |
| ---: | --- | --- |
| 0 | 4 bytes | ASCII `CLM1` |
| 4 | u32 | Flags, bit 0 ignores EOS, other bits zero |
| 8 | u32 | Maximum new tokens |
| 12 | u32 | Number of prompt IDs |
| 16 | u32 | Request ID byte length |
| 20 | u32 | Session ID byte length |
| 24 | u32 | Parent session ID byte length |
| 28 | f32 | Temperature |
| 32 | f32 | Top-p |
| 36 | bytes | Request ID, session ID and parent session ID in that order |
| 36 + ID bytes | u32 array | Template-rendered prompt IDs |

Each ID string is at most 4096 bytes. The gateway passes X-Request-ID or
generates a unique one. It uses X-Dynamo-Session-ID with X-Correlation-ID as
fallback, and X-Dynamo-Parent-Session-ID when present. Missing session IDs
are zero-length.

Each reply frame starts with `u32 type, u32 count`. The count unit depends on
the type. Do not publish draft proposals. Send only final accepted or corrected
target tokens as soon as they are available.

| Type | Count | Payload |
| ---: | --- | --- |
| 1 | 1–4096 IDs | u32 generated IDs in order |
| 2 | 4 words | u32 prompt, completion, cached, finish code (0 length, 1 stop) |
| 3 | 0–65536 bytes | UTF-8 diagnostic, terminal failure |
| 4 | 1–8388608 bytes | Prometheus text for a metrics request only |

A successful generation contains one or more type 1 frames and a single type 2
frame. Usage must match prompt length and all emitted IDs, including structural
tokens. Cached tokens cannot exceed prompt tokens. Length finishes and runs
with ignore_eos must generate the requested count. A metrics request sends
only the four ASCII bytes `MET1` and expects type 4 or an error.

The gateway aborts the Unix connection on HTTP disconnect, a five-second
connection timeout or expiry of the worker exchange deadline (default 7200
seconds). The runtime must observe EOF, reset or failed writes, cancel work
and reclaim state after any GPU uses have finished. No automatic request retry
occurs. The gateway sends HTTP errors before streaming starts and closes an
already-started invalid stream without a final usage chunk or [DONE].
