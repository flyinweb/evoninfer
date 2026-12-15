"""Check first-edit routing and streamed results from a signed Mac installer."""

import argparse
import hashlib
import json
import plistlib
import tempfile
from pathlib import Path

from desktop_download import digest
from measure_m2_code_spans import file_cases
from measure_release_site import mounted, serving, utc

from evoninfer import config, hardware


def check_case(connection, name, inputs, expected):
    """Require exact output and a matching owner trace for one file task."""
    body = dict(
        inputs,
        model=config.MODEL,
        user=f"check-{name}",
        stream=True,
        temperature=0,
        reasoning_effort="off",
        max_tokens=112,
        stream_options={"include_usage": True},
    )
    text = ""
    tokens = None
    done = False
    with connection.open(
        "/v1/chat/completions", "POST", body, timeout=150
    ) as response:
        request_id = response.headers["X-Request-ID"]
        for line in response:
            if line.strip() == b"data: [DONE]":
                done = True
                break
            if not line.startswith(b"data: "):
                continue
            frame = json.loads(line[6:])
            if "error" in frame:
                raise ValueError(f"{name}: stream failed")
            if frame.get("choices"):
                text += frame["choices"][0]["delta"].get("content") or ""
            if frame.get("usage"):
                tokens = frame["usage"]["completion_tokens"]
    if not done or not tokens or text.strip() != expected:
        raise ValueError(f"{name}: incomplete or incorrect streamed answer")
    row = connection.request(f"/evoninfer/traces/{request_id}")
    accepted = row["native"].get("speculative_accepted", 0)
    path = row.get("token_path", "")
    experts = row.get("expert_path", [])
    # A one-row target decode skips the speculative verifier's expert probe.
    # Its token sources must still be present and entirely target generated.
    lookup = name == "read-rate"
    if not (
        row["status"] == 200
        and row["output_tokens"] == tokens
        and len(path) == min(64, tokens)
        and set(path) <= set("TDCHLF")
        and (len(experts) == len(path) or (lookup and not experts))
        and all(len(set(route)) == 8 for route in experts if route)
        and not row["native"].get("lookup_accepted")
        and (
            accepted == 0 and set(path) == {"T"}
            if lookup
            else accepted > 0 and "D" in path and any(experts)
        )
    ):
        raise ValueError(
            f"{name}: unexpected route or trace, accepted={accepted}, tokens={tokens}, path={path}"
        )
    return dict(
        task=name,
        exact_answer=True,
        answer_sha256=hashlib.sha256(text.strip().encode()).hexdigest(),
        output_tokens=tokens,
        speculative_accepted=accepted,
        recent_sources=path,
        expert_rows=sum(bool(route) for route in experts),
    )


def check(image, target, draft):
    """Run a functional check in an isolated home with the optional profile."""
    options = (
        "--context",
        "16384",
        "--slots",
        "1",
        "--max-tokens",
        "224",
        "--effort",
        "off",
        "--agent-profile",
        "throughput",
    )
    with (
        tempfile.TemporaryDirectory() as volume,
        tempfile.TemporaryDirectory() as home,
        mounted(image, Path(volume)) as engine,
        serving(engine, target, draft, Path(home), options) as connection,
    ):
        info = plistlib.loads((engine.parents[1] / "Info.plist").read_bytes())
        connection.request("/evoninfer/tracing", "PUT", {"enabled": True})
        cases = [check_case(connection, *case) for case in file_cases()]
        return dict(
            protocol="signed-first-edit-routing-v1",
            tag="v" + info["CFBundleShortVersionString"],
            source=info["EvonSourceCommit"],
            build=info["CFBundleVersion"],
            image_sha256=digest(image),
            checked_at=utc(),
            host=hardware.identity(),
            model=config.MODEL,
            options=options,
            cases=cases,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("image", "target", "draft", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    record = check(
        args.image.resolve(), args.target.resolve(), args.draft.resolve()
    )
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print("Verified signed first-edit routing and exact streamed output.")
