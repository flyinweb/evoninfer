# API and harness reference

## Connecting

The API listens on loopback. Use the printed `/v1` URL with the standard OpenAI Python client. Set the credential in the caller's environment. `evoninfer key` prints the local key and should be used only in a private terminal.

```sh
export EVONINFER_API_KEY="$(uv run --locked evoninfer key)"
curl -fsS http://127.0.0.1:18767/v1/models -H "Authorization: Bearer $EVONINFER_API_KEY"
```

| Method | Path | Contract |
| --- | --- | --- |
| GET | `/health` | Process readiness and configured model/context. The native worker starts lazily. |
| GET | `/v1/models`, `/v1/models/{id}` | Model discovery and context length |
| POST | `/v1/chat/completions` | Text, text tools, greedy decoding, JSON or SSE, optional final usage chunk |
| POST | `/v1/responses` | Stateless text input, replayed messages, function calls and function outputs, JSON or typed SSE |
| GET | `/evoninfer/diagnostics` | Inference-host hardware and the latest native counters |
| GET | `/evoninfer/activity` | Owner-only snapshot of in-flight Chat and Responses requests with recording enabled |
| GET, DELETE | `/evoninfer/traces` | Recent 100 records in a bounded journal, or clear server-side history |
| GET | `/evoninfer/traces/{id}` | One redacted measurement |
| PUT | `/evoninfer/tracing` | JSON object `{"enabled": true}` or `false` |

The server validates local Host and Origin, requires one numeric Content-Length for JSON bodies and limits payloads to 8 MiB. Bearer authentication applies to all data and management endpoints. The release supports the listed OpenAI protocol subset. Hosted OpenAI features such as stored Responses, `previous_response_id`, web search, uploaded files and background jobs are outside this contract.

## Chat, Responses and Pi

Chat accepts system, developer, user, assistant and tool messages. Tool observations must refer to an earlier assistant tool call. For strict greedy evaluation use `temperature=0`, `top_p=1`, `n=1`. Set `reasoning_effort` to `off`, `low`, `high` or `xhigh` in Chat. Responses maps `reasoning.effort="none"` to `off`. Use `store=false` and send the original input, the returned `function_call` item and a `function_call_output` with the same `call_id` on the next request. The application owns the tool implementation.

```python
stream = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Return only 42."}],
    stream=True,
    stream_options={"include_usage": True},
    extra_headers={"X-Evoninfer-Trace": "on"},
    extra_body={"reasoning_effort": "off"},
)
for part in stream:
    if part.choices and part.choices[0].delta.content:
        print(part.choices[0].delta.content, end="")
```

The engine streams target-committed text during decode. Chat delivers content and reasoning in separate fields. Responses delivers typed text deltas. The final event reconciles the transmitted prefix with the completed answer. Tool arguments and validated JSON are published after parsing. Heartbeat comments keep idle connections alive during prefill. `first_event_ms` measures the first generated payload written to the connection, with a terminal frame as the fallback for an empty answer.

### Repeated jobs with a shared prompt

For local GGUF Chat Completions and Responses, pass the same `prompt_cache_key` (a nonblank string of up to 256 characters) for successive jobs in a trusted workspace. For example, use `extra_body={"prompt_cache_key": "ci-review", "user": "alice"}` with the Python client. Keep the system messages and tool definitions stable and put the changing ticket in the user message. Send the full history required for each call. The key is a routing hint. Never use an API secret as the hint.

EvonBot supplies a random key on local Qwen chat requests for the lifetime of its Work gateway. A new gateway rotates the key. The GGUF worker compares exact tokens and can keep one long checkpoint alongside the moving conversation tail. A changed caller, user, key or leading system messages prevents reuse. With no hint, the first user turn remains part of the scope. A different request can displace the single resident conversation. There is no persistence or reuse of generated answers. MLX routing is unchanged.

Inspect `usage.prompt_tokens_details.cached_tokens` in Chat or `usage.input_tokens_details.cached_tokens` in Responses. A cold request may report zero even with a valid key. For applications serving multiple people, issue separate credentials and provide a stable user identifier. Never treat a caller-supplied field as authentication.

With DFlash2 and `--agent-profile throughput`, a greedy edit request followed by a first multiline `read_file`, `read` or `get_file_contents` result can use normal multi-token verification and history copy. The router looks for edit instructions in the user turn. Other first tool results retain the one-row cap. Chat callers can set `nanoattention_options.verify_cap` to `1` to force that cap or `0` to use the worker's usual draft width. [Source-build verification study](performance/experiments/m2max-first-file-ablation/review.json)

To try indexed span proposals, set `nanoattention_options.lookup_width` to a value from 3 to 32 in a greedy Chat request with DFlash2. The worker builds a request-local 24 KiB index over the last 8,192 confirmed tokens and checks every proposed continuation against the target. Existing edit hints take precedence. `native.lookup_rounds` and `native.lookup_accepted` report use. The index defaults to off. [Code span comparison](performance/experiments/m2max-code-span-routing/review.json)

Install [Pi](https://github.com/earendil-works/pi) and run `uv run --locked evoninfer pi -- --thinking off`. This uses the installed binary, writes a private provider profile under `EVONINFER_HOME/pi` and leaves existing Pi settings intact. The client's tool permissions are controlled by Pi. The live verification script restricts the tool set to `read` and checks a randomly generated file receipt.

## JSON delivery

### Strict structured answers

In **Server → Playground → Request options**, select **JSON Schema · strict**
under **Output format**. Edit **Output schema** or use the included receipt
example with **Agent tool**. Send the request, then select **Return fixture
result**. The inspector shows the automatic tool request and the constrained
answer request as separate calls. Reopen the same session to continue with
its saved schema.

Use a separate answer turn when an agent needs a machine-readable receipt.
Allow automatic tool selection on the action turn. After the tool owner
executes or declines the operation, append its actual result. On the answer
turn, set `tool_choice` to `none` when sending tools. Keep the definitions
unchanged on the GGUF reader to preserve the shared prompt prefix.
Never use the reported status as proof of a write without checking the
tool owner's record.

The following example uses the Python SDK's [structured output request
formats](https://developers.openai.com/api/docs/guides/structured-outputs).
Both calls are independent examples. Choose one route.

```python
import json

contract = {
    "name": "operation_result",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "status": {"type": "string"},
            "receipt": {"type": "string"},
        },
        "required": ["status", "receipt"],
        "additionalProperties": False,
    },
}
instruction = (
    "Copy these fields exactly as JSON: status=passed, receipt=r-demo."
)
chat = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": instruction}],
    response_format={"type": "json_schema", "json_schema": contract},
)
if chat.choices[0].finish_reason == "stop":
    result = json.loads(chat.choices[0].message.content)

response = client.responses.create(
    model="qwen4-35b-a3b",
    input=instruction,
    store=False,
    text={"format": {"type": "json_schema", **contract}},
)
if response.status == "completed":
    result = json.loads(response.output_text)
```

- Every object is closed and requires every declared property. The root
  must be an object. Nested objects, homogeneous arrays, string enums,
  strings, integers, numbers, booleans, null and descriptions are supported.
  Use integer literals for integer fields. The limits are eight schema
  levels, 128 schema nodes, 128 choices per enum and 32,768 characters in
  the ASCII-escaped contract. Unsupported keywords, including references,
  fail before inference with `invalid_json_schema`. A strict schema and
  enabled tools in one request return `unsupported_tool_choice`.
- GGUF sends the schema to the native grammar decoder. The Metal worker
  receives the schema as an instruction and verifies the generated answer
  before delivery. Both reject a malformed completed answer, duplicate
  keys, nonfinite numbers, unexpected tool calls and mismatched fields.
  Strict mode accepts a single answer. It rejects extra choices and
  legacy function calls, including on truncated turns. After a native
  finish event, only metadata can follow. Strict mode never removes
  fences, fills missing fields or retries.
- A completed contract violation returns HTTP 502 with
  `structured_output_invalid`, or an SSE error after streaming starts.
  A provider refusal in an answer or a stream delta produces
  `structured_output_refused`, even alongside valid JSON. The server
  withholds the refusal text and the unverified answer. Track refusals
  separately from schema violations and token limits.
  Streaming holds the answer until verification. A token limit produces
  `length` in Chat or `incomplete` in Responses. Discard partial output,
  even when it looks like JSON. Check values against the source separately.

### JSON object mode and free text

Chat accepts `response_format={"type":"json_object"}`. Stateless Responses accepts `text.format` with the same type. The server validates a completed text answer in this mode. For a natural-language instruction requesting bare JSON, a single Markdown fence around valid JSON can be removed. After an existing tool observation, a malformed final JSON answer or an exact duplicate tool call can trigger one model repair within the remaining output budget. The repair uses the existing observation without executing tools. A syntactically valid but factually incorrect answer remains a model error. Timings and usage cover both attempts. Numerical retry and JSON repair counts are visible in recorded requests.

## Per-call performance

Owner authentication authorizes `GET /evoninfer/keys`, `POST /evoninfer/keys` with a name and `DELETE /evoninfer/keys/{id}`. Application credentials are accepted on inference and model-listing endpoints. Their secrets appear only in the creation response.

The owner can read `GET /evoninfer/usage/{days}` with `1`, `7`, or `30` UTC calendar days. Omitting the period selects seven days. The response includes live TCP connections, queued and generating requests, completed API requests, errors, input and output tokens, and the last request for each named key. `denied_requests` counts public API requests with invalid or missing credentials separately. These daily aggregates survive engine restarts and work when per-call tracing is off. Application keys receive HTTP 403 on this endpoint.

For a completed GGUF request, the trace includes `native.reused_prefix_tokens` and
`native.new_prefill_tokens` when the reader reports valid prompt and cache counts.
Their sum is the input length. Zero means an observed miss. Missing counters mean
the reader did not provide a usable measurement. These are conversation-state
counts, independent of the SSD weight-row cache.

Select **Request traces → Swimlanes** for overlapping calls on a shared wall clock. A request's detail uses its own monotonic clock. New native builds provide measured prefill and decode boundaries. Older records retain their aggregate fields. The guarded management endpoints expose `POST /evoninfer/unload` for a quiescent worker and `PUT /evoninfer/credential` for local API key rotation. The latter requires the active bearer key.

Read `X-Request-ID` and `X-Evoninfer-Trace` from response headers. Recording defaults to off. Send `X-Evoninfer-Trace: on` or `off` to override the server setting for one request. An authorized failed data-plane request also records its final status when enabled. Management polling and unauthenticated traffic do not allocate trace rows. A record is visible after the handler finishes.

Open **Server → Request traces → Live** to follow recorded requests. The visible view polls `/evoninfer/activity` every 500 ms. Each item has a request ID, phase, elapsed time, completed queue wait and assigned slot when available. Several clients can wait for the same Metal worker. The **Inference** phase includes prefill. A short call can finish between polls and still appear in the trace history.

For native streams, `committed` counts output tokens excluding EOS. `token_path` keeps the last 64 sources in order. `T` marks a target token, `D` a DFlash2 prediction, `L` an indexed span, `C` a history copy, `H` a request hint, `F` a forced thinking boundary and `?` an unknown source. The optional `expert_path` aligns with these marks. Each available row holds the eight experts used to process that token in the target's final MoE layer. Missing observations are `null`. Chat callers can set `nanoattention_options.route_probe` to `false` to skip expert capture. Buffered generation can report timings alone. Completed traces keep the paths only when the count agrees with output usage. These paths exclude prompt text, output text and token IDs.

| Field | Meaning |
| --- | --- |
| `queue_ms` / `prepare_ms` | Wall time waiting for admission and preparing the native request |
| `native.prefill_seconds` / `native.decode_seconds` | Worker time processing new input and generating output |
| `decode_tps` | Output token count divided by native decode seconds |
| `first_event_ms` / `delivery_ms` / `total_ms` | Elapsed checkpoints from one monotonic clock |
| `input_tokens` / `output_tokens` | Usage reported by the inference backend |
| `spans[]` | Ordered by completion. Each phase has a name and monotonic start and end offsets in milliseconds from request arrival. The timeline uses the offsets and preserves nesting. |
| `native.*` | Available numeric counters for prefix reuse, speculative acceptance, slots, Metal and disk |
| `status` / `error` | Final operation status and sanitized failure category |

HTTP 400 denotes malformed or unsupported input, 401 invalid credentials, 403 origin denial, 413 a body limit, 415 the wrong content type, 429 full admission and 502 a backend failure. A saturated API supplies Retry-After. A stream may emit a terminal error after HTTP 200 headers have been sent. Retrying a tool-using request requires caller-side deduplication of real tool effects.

The original management prefix `/nano/` and per-call header `X-Nano-Trace` remain supported. Both trace response headers carry the same value. Contradictory request headers receive HTTP 400. The `nanoattention` measurement object and `nanoattention_options` extension retain their upstream wire names.
