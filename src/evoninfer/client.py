"""A local client for the bundled evaluators. It never follows redirects."""

import json
import urllib.error
import urllib.parse
import urllib.request

from evoninfer.config import MODEL


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Prevent local bearer credentials from following a redirect."""

    def redirect_request(self, *args):
        return None


def endpoint(url: str) -> str:
    """Allow local HTTP or an explicitly selected TLS-protected remote server."""
    u = urllib.parse.urlsplit(url)
    local = u.scheme == "http" and u.hostname in {
        "127.0.0.1",
        "localhost",
        "::1",
    }
    if (
        not (local or u.scheme == "https" and u.hostname)
        or u.username is not None
        or u.password is not None
        or u.query
        or u.fragment
        or u.path.rstrip("/") != "/v1"
    ):
        raise ValueError("Use loopback HTTP or HTTPS with a /v1 base path")
    if u.port is not None and u.port == 0:
        raise ValueError("Port 0 is not a connectable API port")
    return url.rstrip("/")


def tools_for(items):
    """Convert local function specifications to the Chat Completions shape."""
    return [{"type": "function", "function": item} for item in items]


def calls(msg):
    """Decode the function names and arguments in an assistant tool-call batch."""
    return [
        (c["id"], c["function"]["name"], json.loads(c["function"]["arguments"]))
        for c in msg.get("tool_calls", [])
    ]


def tool_result(cid, name, value):
    """Return a message linked to the initiating tool call."""
    return dict(role="tool", tool_call_id=cid, name=name, content=value)


class Client:
    """Run a single case with a unique user scope and optional trace correlation."""

    def __init__(
        self,
        url,
        key,
        user,
        effort="off",
        cancel=None,
        metrics=False,
        *,
        moe_mode=None,
        external_model=None,
    ):
        self.url = endpoint(url)
        self.key, self.user, self.effort = key, user, effort
        self.metrics = metrics
        self.moe_mode = moe_mode
        self.external_model = external_model
        self.cancel = cancel
        self.requests = []
        self.http = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), NoRedirect()
        )

    def turn(self, msgs, tools=(), cap=768):
        if self.cancel and self.cancel():
            raise InterruptedError("Run cancelled")
        body = dict(
            model=self.external_model or MODEL,
            messages=msgs,
            temperature=0,
        )
        if self.external_model is None or self.effort is not None:
            body.update(
                max_completion_tokens=cap,
                user=self.user,
                reasoning_effort=self.effort,
            )
        else:
            body["max_tokens"] = cap
        if tools:
            body["tools"] = tools
        if self.moe_mode is not None:
            body["nanoattention_options"] = {"moe_mode": self.moe_mode}
        req = urllib.request.Request(
            self.url + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                **({"Authorization": "Bearer " + self.key} if self.key else {}),
                **({"X-Nano-Trace": "on"} if self.metrics else {}),
            },
        )
        try:
            with self.http.open(req, timeout=900) as response:
                r = json.load(response)
                self.requests.append(
                    dict(
                        id=response.headers.get("X-Request-ID"),
                        traced=response.headers.get("X-Nano-Trace") == "on",
                        usage=r.get("usage") or {},
                        **(
                            {
                                "metrics": {
                                    k: v
                                    for k, v in r.get(
                                        "nanoattention", {}
                                    ).items()
                                    if k
                                    in (
                                        "hint_rounds",
                                        "hint_accepted",
                                        "speculative_batches",
                                        "speculative_proposed",
                                        "speculative_accepted",
                                        "draft_gpu_seconds",
                                        "verify_gpu_seconds",
                                        "native_attempts",
                                        "json_repair",
                                        "decode_seconds",
                                        "prefill_seconds",
                                        "static_prefix_reused",
                                        "new_prefill_tokens",
                                        "json_fence_removed",
                                        "numerical_retries",
                                        "reused_prefix_tokens",
                                    )
                                    and type(v) in (int, float)
                                }
                            }
                            if self.metrics
                            else {}
                        ),
                    )
                )
        except urllib.error.HTTPError as exc:
            self.requests.append(
                dict(id=exc.headers.get("X-Request-ID"), status=exc.code)
            )
            raise ValueError(f"API returned HTTP {exc.code}") from exc
        if self.cancel and self.cancel():
            raise InterruptedError("Run cancelled")
        choice = r["choices"][0]
        if choice["finish_reason"] == "length" and tools:
            raise ValueError(f"Output limit reached ({cap} tokens)")
        return choice["message"]
