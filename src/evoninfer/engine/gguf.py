"""Serve disk-mapped Qwen4 weights through a private, single-slot llama.cpp worker."""

import contextlib
import hashlib
import http.client
import json
import os
import re
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from evoninfer import config, paged_model, structured
from evoninfer.engine.admission import FusedGate
from evoninfer.engine.prefix_store import PrefixStore
from evoninfer.engine.sessions import conversation_key
from evoninfer.http import RequestError
from evoninfer.vendor import qwen4_adapter

DEFAULT_SYSTEM = (
    "Follow the requested output format exactly. When the user requests only JSON, "
    "return the JSON value directly without Markdown fences or a preamble. "
    "Use tool results for facts returned by tools."
)


# Give the model both forms. Changing tool arguments after generation can
# silently change the source line being replaced.
INDENTATION_EXAMPLE = (
    "Check the first character of each tool argument. If the user asks for "
    "unindented text, begin immediately with the first nonblank character "
    '(e.g. "let x = 1", never "    let x = 1"). Otherwise preserve leading '
    "whitespace exactly. Keep all internal whitespace."
)
INDENTATION_REQUEST = re.compile(
    r"\b(?:unindent(?:ed)?|indent(?:s|ed|ation|ing)?|dedent(?:ed)?|leading (?:spaces?|tabs?|whitespace))\b|缩进|行首空(?:格|白)",
    re.IGNORECASE,
)


def indentation_history(messages):
    """Keep one fixed example next to the user's whitespace instruction."""
    for index, message in enumerate(messages):
        text = message.get("content")
        if (
            message["role"] == "user"
            and isinstance(text, str)
            and INDENTATION_REQUEST.search(text)
        ):
            return [
                *messages[: index + 1],
                {"role": "system", "content": INDENTATION_EXAMPLE},
                *messages[index + 1 :],
            ]
    return None


def prompt_length(worker, request):
    """Measure the actual private chat template, including tool definitions."""
    prompt = worker.json("/apply-template", request)["prompt"]
    return len(
        worker.json(
            "/tokenize",
            dict(content=prompt, add_special=True, parse_special=True),
        )["tokens"]
    )


def prefix_scope(payload, application_id):
    """Allow explicit reuse across tickets in one private agent namespace."""
    key = payload.get("prompt_cache_key")
    if key is None:
        scope = conversation_key(payload)
        return (application_id, scope) if scope is not None else None
    if not isinstance(key, str) or not key.strip() or len(key) > 256:
        raise RequestError(
            "prompt_cache_key must be a nonblank string of at most 256 characters"
        )
    # A key is a routing hint, never a credential or a substitute for the
    # worker's exact token comparison. Keep different system prompts apart.
    system = []
    for message in payload["messages"]:
        if message["role"] != "system":
            break
        system.append(message)
    raw = json.dumps(
        [payload.get("user"), key, system],
        sort_keys=True,
        separators=(",", ":"),
    )
    return application_id, "agent", hashlib.sha256(raw.encode()).digest()


def expert_scope(payload, application_id):
    """Keep workspace heat across turns without retaining project text or paths."""
    workspace = payload.get("prompt_cache_key")
    if not workspace:
        return None
    metadata = payload.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}

    def label(key):
        value = metadata.get(key)
        return value[:128] if isinstance(value, str) else ""

    messages = payload.get("messages", [])
    text = " ".join(
        m["content"][:1024]
        for m in messages[:8]
        if m.get("role") in ("user", "system")
        and isinstance(m.get("content"), str)
    ).lower()
    language = label("language") or next(
        (
            lang
            for lang, pattern in (
                ("python", r"\bpython\b|\.py\b|\bdef \w+\("),
                ("rust", r"\brust\b|\.rs\b"),
                ("swift", r"\bswift\b"),
                ("typescript", r"\btypescript\b|\.tsx?\b"),
                ("javascript", r"\bjavascript\b|\.jsx?\b"),
                ("cpp", r"c\+\+|\.cpp\b"),
                ("go", r"\bgolang\b|\.go\b"),
            )
            if re.search(pattern, text)
        ),
        "other",
    )
    task = label("task") or (
        "tool"
        if payload.get("tools")
        else "code"
        if language != "other"
        else "chat"
    )
    raw = json.dumps(
        [
            application_id,
            payload.get("user"),
            workspace,
            label("repository"),
            language,
            task,
        ],
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(raw).hexdigest()


def expert_budget(binary, reader):
    """Accept only a bounded local policy on the mapped, target-only worker."""
    value = os.environ.get("EVONINFER_GGUF_EXPERT_MIB", "0")
    if value == "0":
        return 0
    if value not in {"64", "128", "256", "512", "1024", "2048"}:
        raise ValueError(
            "Expert hints require 0, 64, 128, 256, 512, 1024 or 2048 MiB"
        )
    if not (
        reader
        and reader.metal
        and reader.row_mib
        and not reader.draft
        and not getattr(reader, "feedback", None)
        and Path(binary).with_name("evon-experts-v1").is_file()
    ):
        raise ValueError(
            "Expert hints require a mapped Metal reader without a draft"
        )
    return int(value)


class LocalConnection(http.client.HTTPConnection):
    """Reach only the worker inside its owner-only temporary directory."""

    def __init__(self, path, timeout):
        super().__init__("localhost", timeout=timeout)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def worker_command(binary, model, socket_path, context):
    """Build a bounded single-slot reader without a second RAM prompt cache."""
    return [
        binary,
        "--model",
        model,
        "--alias",
        config.MODEL,
        "--host",
        socket_path,
        "--ctx-size",
        str(context),
        "--parallel",
        "1",
        "--batch-size",
        "128",
        "--ubatch-size",
        "64",
        "--load-mode",
        "mmap",
        "--lazy-mode",
        "on",
        "--device",
        "none",
        "--n-gpu-layers",
        "0",
        "--cpu-moe",
        "--fit",
        "off",
        "--cache-ram",
        "0",
        "--ctx-checkpoints",
        "2",
        "--checkpoint-min-step",
        "512",
        "--no-repack",
        "--no-warmup",
        "--no-mmproj",
        "--offline",
        "--no-webui",
        "--jinja",
        "--log-disable",
    ]


def advise_first_shard(model):
    """Advise only the front of the IQ1_S transformer shard during launch."""
    import fcntl
    import struct
    import sys

    from evoninfer.memory import pressure

    sent = 0
    if sys.platform != "darwin" or not Path(model).name.endswith(
        "-00001-of-00002.gguf"
    ):
        return sent
    # Darwin sys/fcntl.h defines F_RDADVISE as 44 and struct radvisory
    # as an off_t followed by an int. No data is copied to Python.
    step = 128 << 20
    with contextlib.suppress(OSError), open(model, "rb") as source:
        if os.fstat(source.fileno()).st_size != 9752076384:
            return 0
        while sent < 3072 << 20 and pressure() == 1:
            fcntl.fcntl(source, 44, struct.pack("@qi4x", sent, step))
            sent += step
    return sent


class Worker:
    """Own the mapped model process and a parent-death pipe."""

    def __init__(
        self,
        binary,
        model,
        context,
        reader=None,
        *,
        expert_mib=0,
        limit=0,
        fused=False,
        join_tail=False,
        compact=False,
        first_launch=False,
        snapshots=False,
    ):
        self.folder = tempfile.TemporaryDirectory(
            prefix="evon-gguf-", dir="/tmp"
        )
        self.socket = self.folder.name + "/engine.sock"
        self.watcher = self.process = None
        self.prefix_scope = None
        self.compact = compact
        self.launch_advice = 0
        try:
            argv = worker_command(binary, model, self.socket, context)
            env = os.environ.copy()
            env.pop("EVON_PLE_COMPACT", None)
            if compact:
                env["EVON_PLE_COMPACT"] = "1"
            env.pop("EVON_PLE_JOIN_TAIL", None)
            if join_tail:
                env["EVON_PLE_JOIN_TAIL"] = "1"
            env.pop("EVON_PLE_FUSED_GATE", None)
            if fused:
                env["EVON_PLE_FUSED_GATE"] = "1"
            if snapshots:
                argv.extend(["--slot-save-path", self.folder.name + "/"])
            # Only an explicitly selected local reader may change model semantics.
            env.pop("EVON_QWEN_FEEDBACK", None)
            for key in (
                "EVON_EXPERT_MIB",
                "EVON_EXPERT_LIMIT_MIB",
                "EVON_EXPERT_ROUTES",
                "EVON_EXPERT_AUTO",
                "EVONINFER_GGUF_EXPERT_MIB",
            ):
                env.pop(key, None)
            if expert_mib:
                admission = getattr(reader, "check_expert_pages", None)
                if admission in ("full", "sample"):
                    env["EVON_EXPERT_AUTO"] = admission
                if getattr(reader, "trace_selected_ids", False):
                    env["EVON_EXPERT_ROUTES"] = "1"
                env["EVON_EXPERT_MIB"] = str(expert_mib)
                env["EVON_EXPERT_LIMIT_MIB"] = str(limit >> 20)
            feedback = getattr(reader, "feedback", None)
            if feedback is not None:
                if (
                    feedback not in ("sham", "serial")
                    or not reader.metal
                    or reader.draft
                    or not Path(binary).with_name("evon-feedback-v1").is_file()
                ):
                    raise ValueError(
                        "Recirculation requires a patched single-slot Metal reader without a draft"
                    )
                env["EVON_QWEN_FEEDBACK"] = feedback
            if reader is not None:
                argv = reader.configure(argv)
                env["EVONINFER_PLE_MIB"] = str(reader.row_mib)
                # A study can request aggregate row counters. Never inherit
                # tracing from a desktop user's shell.
                if getattr(reader, "trace_rows", False):
                    env["EVONINFER_PLE_TRACE"] = "1"
                else:
                    env.pop("EVONINFER_PLE_TRACE", None)
                    env.pop("EVONINFER_PLE_LOOKAHEAD", None)
            self.process = subprocess.Popen(
                argv,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                process_group=0,
            )
            # If the API process dies before normal cleanup, EOF terminates the
            # private worker group. This watcher keeps the group ID from reuse.
            self.watcher = subprocess.Popen(
                [
                    "/bin/sh",
                    "-c",
                    'read -r unused; kill -TERM -- "-$1"',
                    "evon-gguf",
                    str(self.process.pid),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                process_group=self.process.pid,
            )
            if compact and first_launch:
                self.launch_advice = advise_first_shard(model)
        except BaseException:
            self.close()
            raise

    def ready(self):
        deadline = time.monotonic() + 120
        while self.process.poll() is None and time.monotonic() < deadline:
            connection = LocalConnection(self.socket, 1)
            try:
                connection.request("GET", "/health")
                if connection.getresponse().status == 200:
                    return
            except (OSError, http.client.HTTPException):
                pass
            finally:
                connection.close()
            time.sleep(0.02 if self.compact else 0.1)
        raise RequestError(
            "The disk-backed worker could not load both GGUF files. Check Model setup.",
            503,
        )

    def json(self, route, body):
        with contextlib.closing(LocalConnection(self.socket, 60)) as connection:
            connection.request(
                "POST",
                route,
                json.dumps(body),
                {"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            if response.status != 200:
                raise RequestError(
                    "The GGUF tokenizer could not format this chat or tool history.",
                    400,
                )
            return json.load(response)

    def close(self):
        if self.watcher:
            self.watcher.stdin.close()
        if self.process and self.process.poll() is None:
            if not self.watcher:
                self.process.terminate()
            try:
                self.process.wait(3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.watcher:
            self.watcher.wait()
        self.folder.cleanup()


class GgufBackend:
    """Run one Metal or CPU Qwen worker behind EvonInfer admission and tracing."""

    # AX-02 only. The scoped plain-text study lacks paired Code receipts.
    _preserve_plain_catalog = False

    def __init__(
        self, binary, model, profile, limit, reader=None, *, study=None
    ):
        if not os.access(binary, os.X_OK):
            raise ValueError("Install the EvonWork disk-backed GGUF runtime.")
        self.reader = reader
        self.expert_mib = (
            expert_budget(binary, reader) if study is not None else 0
        )
        self.limit = limit
        minimum = (
            paged_model.MINIMUM[reader.variant]
            if reader
            else paged_model.MIN_BUDGET
        )
        if limit < minimum or profile["slots"] != 1:
            raise ValueError(
                f"This disk-backed profile needs at least {minimum >> 30} GiB of engine memory and one conversation."
            )
        if reader and reader.prefill in paged_model.LONG_BATCHES:
            if profile["context"] != paged_model.LONG_CONTEXT:
                raise ValueError(
                    f"{reader.prefill} needs exactly 32,768 context tokens."
                )
        elif profile["context"] > paged_model.MAX_CONTEXT:
            raise ValueError(
                f"This disk-backed profile allows at most {paged_model.MAX_CONTEXT:,} context tokens."
            )
        self.binary, self.model = binary, model
        self.context, self.maximum, self.effort = (
            profile["context"],
            profile["max_tokens"],
            profile["effort"],
        )
        policy = paged_model.prefill_policy(
            reader,
            paged_model.capabilities(binary),
            profile.get("disk_mib", 0),
            study=study,
        )
        self.prefix_requested = policy.persist
        self.compact = policy.compact
        self.join_tail = policy.join_tail
        self.fused = policy.fused
        self.prefix_stats = dict(
            writes=0, reads=0, failures=0, write_bytes=0, read_bytes=0
        )
        self.store = None
        if policy.persist:
            try:
                self.store = PrefixStore(
                    binary,
                    model,
                    self.context,
                    reader,
                    profile["disk_mib"] << 20,
                    self.fused,
                    self.join_tail,
                    self.compact,
                )
            except (OSError, ValueError):
                # Optional disk state must never prevent ordinary cold inference.
                self.prefix_stats["failures"] += 1
        self.gate = FusedGate(15)
        self.lock = threading.Lock()
        self.native = None
        self.active = False
        self.memory = {}
        self.include_resident = True
        self.worker_starts = self.failures = 0

    def prepare(self, payload):
        return self.prepare_scoped(payload, None)

    def prepare_scoped(self, payload, application_id):
        """Scope exact state to a caller and conversation or explicit agent key."""
        _, tools, budget, effort = qwen4_adapter.validate_qwen4_options(
            structured.adapter_payload(payload), self.maximum, self.effort
        )
        scope = prefix_scope(payload, application_id)
        # The public validator already checked all roles, text and tool schemas.
        # Preserve OpenAI tool argument strings for llama.cpp's template parser.
        messages = [
            {
                key: value
                for key, value in message.items()
                if key
                in (
                    "role",
                    "content",
                    "tool_calls",
                    "tool_call_id",
                    "name",
                    "reasoning_content",
                )
            }
            for message in payload["messages"]
        ]
        if messages[-1]["role"] == "tool" and not any(
            message["role"] == "system" for message in messages
        ):
            messages.insert(0, {"role": "system", "content": DEFAULT_SYSTEM})
        request = dict(
            model=config.MODEL,
            messages=messages,
            max_tokens=budget,
            temperature=0,
            stream=True,
            stream_options={"include_usage": True},
            cache_prompt=False,
            chat_template_kwargs={
                "reasoning_effort": effort,
                "enable_thinking": effort != "off",
            },
        )
        if payload.get("prompt_cache_key") is not None:
            request["evon_agent_anchor"] = True
            if self.expert_mib:
                request["evon_expert_scope"] = expert_scope(
                    payload, application_id
                )
        if tools:
            request.update(
                tools=tools, tool_choice=payload.get("tool_choice", "auto")
            )
            if "parallel_tool_calls" in payload:
                request["parallel_tool_calls"] = payload["parallel_tool_calls"]
        constrained = payload.get("response_format", {}).get("type") in (
            "json_schema",
            "json_object",
        )
        if constrained and tools:
            raise RequestError(
                "Use tool_choice=none for JSON output after tool selection.",
                400,
                "unsupported_tool_choice",
            )
        # The adapter validates the catalog, then removes disabled tools.
        # Keep its original order on scoped tool returns to preserve token IDs.
        scoped_return = (
            self._preserve_plain_catalog
            and payload.get("prompt_cache_key") is not None
            and messages[-1]["role"] == "tool"
            and payload.get("tool_choice") == "none"
            and bool(payload.get("tools"))
        )
        if (constrained or scoped_return) and payload.get("tools"):
            request.update(tools=payload["tools"], tool_choice="none")
        if payload.get("response_format"):
            request["response_format"] = payload["response_format"]
        previous = getattr(self, "native", None)
        worker = self.worker()
        # A cold launch can outlast the admission sample by several seconds.
        if worker is not previous and getattr(self, "guard", None):
            self.guard.check()
        length = prompt_length(worker, request)
        if scoped_return and not constrained and length + budget > self.context:
            # Never sacrifice output reserve for a plain-text cache hint.
            del request["tools"]
            length = prompt_length(worker, request)
        if (
            tools
            and effort == "off"
            and self.reader
            and self.reader.variant == paged_model.BALANCED
            and 16384 <= length <= self.context - budget
        ):
            history = indentation_history(messages)
            if history is not None:
                candidate = dict(request, messages=history)
                size = prompt_length(worker, candidate)
                if size + budget <= self.context:
                    request, length = candidate, size
        room = self.context - length
        if budget > room:
            if room <= 0 or not payload.get("nanoattention_options", {}).get(
                "fit_output_to_context"
            ):
                raise qwen4_adapter.ContextLengthExceeded(
                    self.context, length, budget
                )
            request["max_tokens"] = room
        return request, None, scope

    def worker(self):
        with self.lock:
            if not self.native or self.native.process.poll() is not None:
                if self.native:
                    self.native.close()
                self.native = Worker(
                    self.binary,
                    self.model,
                    self.context,
                    self.reader,
                    expert_mib=self.expert_mib,
                    fused=self.fused,
                    join_tail=self.join_tail,
                    compact=self.compact,
                    first_launch=self.worker_starts == 0,
                    snapshots=self.store is not None,
                    limit=self.limit,
                )
                self.worker_starts += 1
            worker = self.native
        worker.ready()
        return worker

    def stream_plan(self, plan, emit):
        return plan[0], emit, plan[2]

    def _restore(self, worker, request, scope):
        if not self.store or request["cache_prompt"]:
            return None
        key = self.store.key(scope, request)
        if not key:
            return None
        incoming = Path(worker.folder.name) / "restore.bin"
        try:
            path = self.store.stage(key, incoming)
            if path:
                try:
                    result = worker.json(
                        "/slots/0?action=restore", {"filename": incoming.name}
                    )
                    if not 0 < result.get("n_restored", 0) < self.context:
                        raise ValueError("Invalid restored token count")
                    self.prefix_stats["reads"] += 1
                    self.prefix_stats["read_bytes"] += incoming.stat().st_size
                    request["cache_prompt"] = True
                    return None
                except (
                    OSError,
                    ValueError,
                    RequestError,
                    http.client.HTTPException,
                ):
                    path.unlink(missing_ok=True)
                    self.prefix_stats["failures"] += 1
        finally:
            incoming.unlink(missing_ok=True)
        request["evon_capture_prefix"] = True
        return key

    def execute(self, plan):
        request, emit, scope = plan
        with self.lock:
            self.active = True
        try:
            worker = self.worker()
            # Only a completed turn on this worker can seed the next one.
            # The reader itself compares token IDs and restores exact state.
            request["cache_prompt"] = (
                scope is not None and scope == worker.prefix_scope
            )
            worker.prefix_scope = None
            key = None
            if self.store:
                try:
                    for name in ("prefix.tmp", "prefix.bin"):
                        (Path(worker.folder.name) / name).unlink(
                            missing_ok=True
                        )
                    key = self._restore(worker, request, scope)
                except (OSError, ValueError):
                    self.prefix_stats["failures"] += 1
            with contextlib.closing(
                LocalConnection(worker.socket, 300)
            ) as connection:
                connection.request(
                    "POST",
                    "/v1/chat/completions",
                    json.dumps(request),
                    {"Content-Type": "application/json"},
                )
                response = connection.getresponse()
                if response.status != 200:
                    error = json.loads(response.read(32768)).get("error", {})
                    raise RequestError(
                        str(
                            error.get(
                                "message", "GGUF worker rejected the request."
                            )
                        )[:1000],
                        response.status,
                    )
                constrained = request.get("response_format", {}).get(
                    "type"
                ) in ("json_schema", "json_object")
                if constrained:
                    answer = collect(response, None, constrained=True)
                    structured.verify_result(answer, structured.schema(request))
                elif request.get("tool_choice") == "none":
                    answer = collect(response, emit, disabled=True)
                elif request.get("parallel_tool_calls") is False:
                    answer = collect(response, emit, single=True)
                else:
                    answer = collect(response, emit)
                worker.prefix_scope = scope
                if key:
                    output = Path(worker.folder.name) / "prefix.bin"
                    try:
                        size = self.store.save(key, output)
                        self.prefix_stats["writes"] += int(size > 0)
                        self.prefix_stats["write_bytes"] += size
                    except (OSError, ValueError):
                        self.prefix_stats["failures"] += 1
                    finally:
                        with contextlib.suppress(OSError):
                            output.unlink(missing_ok=True)
                return answer
        except BaseException:
            self.failures += 1
            raise
        finally:
            with self.lock:
                self.active = False

    def unload_if_idle(self, graceful=True):
        with self.lock:
            if self.active or self.gate.outstanding():
                return False
            self._close()
            return True

    def _close(self):
        if self.native:
            self.native.close()
            self.native = None

    def abort(self):
        with self.lock:
            self._close()

    close = abort


def check_single_delta(choice, delta, calls):
    """Refuse extra actions before any tool proposal reaches the caller."""
    parts = delta.get("tool_calls")
    if parts is None:
        parts = []
    if (
        type(choice.get("index", 0)) is not int
        or choice.get("index", 0) != 0
        or choice.get("finish_reason") == "function_call"
        or delta.get("function_call") is not None
        or not isinstance(parts, list)
        or len(parts) > 1
    ):
        raise RequestError(
            "Unexpected tool envelope.", 502, "invalid_tool_call"
        )
    if not parts:
        return
    part = parts[0]
    if (
        not isinstance(part, dict)
        or type(part.get("index")) is not int
        or part["index"] != 0
        or (part.get("id") and calls and calls[0]["id"])
    ):
        raise RequestError(
            "The reader exceeded the single tool call limit.",
            502,
            "unexpected_tool_call",
        )


def collect(response, emit, *, constrained=False, disabled=False, single=False):
    """Deliver committed text and reconstruct OpenAI's indexed tool calls."""
    message = {"role": "assistant", "content": ""}
    calls = {}
    usage = {}
    finished = None
    metrics = {}
    identifier = created = None
    for line in response:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            if finished is None or identifier is None:
                break
            prompt = usage.get("prompt_tokens")
            details = usage.get("prompt_tokens_details")
            if type(prompt) is int and isinstance(details, dict):
                cached = details.get("cached_tokens")
                if type(cached) is int and 0 <= cached <= prompt:
                    metrics.update(
                        reused_prefix_tokens=cached,
                        new_prefill_tokens=prompt - cached,
                    )
            if single and calls and finished == "length":
                raise RequestError(
                    "The reader truncated a tool proposal.",
                    502,
                    "truncated_tool_call",
                )
            if single and (bool(calls) != (finished == "tool_calls")):
                raise RequestError(
                    "The reader did not complete a single tool call.",
                    502,
                    "invalid_tool_call",
                )
            if calls:
                message["tool_calls"] = [calls[k] for k in sorted(calls)]
            return dict(
                id=identifier,
                created=created,
                object="chat.completion",
                model=config.MODEL,
                choices=[
                    dict(index=0, message=message, finish_reason=finished)
                ],
                usage=usage,
                nanoattention=metrics,
            )
        chunk = json.loads(data)
        if "error" in chunk:
            raise RequestError(
                str(chunk["error"].get("message", "GGUF generation failed."))[
                    :1000
                ],
                502,
            )
        identifier, created = chunk["id"], chunk["created"]
        usage = chunk.get("usage") or usage
        if timings := chunk.get("timings"):
            metrics["decode_seconds"] = timings.get("predicted_ms", 0) / 1000
            metrics["prefill_seconds"] = timings.get("prompt_ms", 0) / 1000
            for name in ("predicted_n", "draft_n", "draft_n_accepted"):
                if name in timings:
                    metrics[name] = timings[name]
        choices = chunk.get("choices", [])
        if constrained:
            structured.verify_chunk(choices, finished)
        if single and (
            not isinstance(choices, list)
            or len(choices) > 1
            or (
                choices
                and (
                    finished is not None
                    or not isinstance(choices[0], dict)
                    or not isinstance(choices[0].get("delta", {}), dict)
                )
            )
        ):
            raise RequestError(
                "Unexpected reader choice.", 502, "invalid_tool_call"
            )
        for choice in choices:
            delta = choice.get("delta", {})
            if single:
                check_single_delta(choice, delta, calls)
            if disabled and (
                delta.get("tool_calls") not in (None, [])
                or delta.get("function_call") is not None
                or choice.get("finish_reason")
                in ("tool_calls", "function_call")
            ):
                raise RequestError(
                    "The reader proposed a tool while dispatch was disabled.",
                    502,
                    "unexpected_tool_call",
                )
            for field in ("content", "reasoning_content"):
                if value := delta.get(field):
                    message[field] = message.get(field, "") + value
                    if emit:
                        emit(field, value)
            for part in delta.get("tool_calls") or []:
                call = calls.setdefault(
                    part["index"],
                    dict(
                        type="function",
                        id="",
                        function={"name": "", "arguments": ""},
                    ),
                )
                if part.get("id"):
                    call["id"] = part["id"]
                for key in ("name", "arguments"):
                    call["function"][key] += (
                        part.get("function", {}).get(key) or ""
                    )
            finished = choice.get("finish_reason") or finished
    raise RequestError(
        "The GGUF worker closed before the generation finished.", 502
    )
