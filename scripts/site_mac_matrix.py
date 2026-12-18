"""Render source profile evidence independently of signed release qualifications."""

import hashlib
import json
import math
from html import escape

BASE = "/benchmarks/mac-matrix/"
ASSETS = (
    "/mac-matrix.js",
    "/mac-matrix.css",
    *(BASE + name + ".json" for name in ("profiles", "quality", "tools")),
)
# The reviewed catalog binds both raw case digests, receipts and measurement commits.
CATALOG_SHA = "61f54d58fd481e2f54459d7be8de22a4cb9c38e9feb47f892a428e2e291889c4"
SOURCE = "https://github.com/flyinweb/evoninfer/blob/44a242f650ec380d1f70a6502be7dc1a3554209f/docs/performance"
LABELS = {
    "iq1": "IQ1_S",
    "iq2": "IQ2_XXS",
    "q4": "Q4",
    "q4-draft": "Q4 + DFlash2",
}
REFERENCE = dict(
    chip="Apple M2 Max", gpu_cores=38, ram_bytes=96 << 30, arch="arm64"
)
CONDITIONS = ("tier", "budget_mib", "context", "variant", "draft", "kernel")


def _require(test, message):
    if not test:
        raise ValueError("Mac profile evidence: " + message)


def _read(path, digest):
    raw = path.read_bytes()
    _require(
        hashlib.sha256(raw).hexdigest() == digest, "unreviewed " + path.name
    )
    return json.loads(raw)


def _passed(arm):
    cases = arm["cases"]
    _require(
        [x["id"] for x in cases] == [f"multiple_{i}" for i in range(0, 200, 8)],
        "tool case coverage",
    )
    for case in cases:
        _require(
            "error" not in case
            and case["passed"] is (case["reason"] == "pass"),
            "invalid tool verdict",
        )
    return {i["id"].removeprefix("multiple_") for i in cases if i["passed"]}


def _metrics(arm, tools, control):
    _require(
        all(arm[k] == tools[k] for k in CONDITIONS),
        "profile drift across studies",
    )
    for record in (arm, tools):
        mem = record["memory"]
        _require(
            not mem["blocked"]
            and 0
            < mem["peak_bytes"]
            <= mem["limit_bytes"]
            == record["budget_mib"] << 20,
            "memory admission",
        )
    jobs = arm["cases"]
    _require(
        [c["ticket"] for c in jobs] == ["Q-104", "Q-218", "Q-362", "Q-419"],
        "CI coverage",
    )
    wall = tokens = decode = 0
    for case in jobs:
        calls = case["calls"]
        _require(
            [c["step"] for c in calls]
            == [
                "warmup",
                "lookup",
                "receipt",
                "followup",
                "other_key",
                "report",
            ],
            "workflow order",
        )
        _require(
            all(
                case[k]
                for k in (
                    "passed",
                    "receipt_ok",
                    "followup_ok",
                    "warmup_ok",
                    "isolated",
                    "report_ok",
                )
            )
            and all(c["stream_exact"] for c in calls)
            and calls[4]["cached"] == 0,
            "incomplete or cross-scope workflow",
        )
        seconds = sum(c["seconds"] for c in calls[1:4])
        _require(
            seconds > 0
            and math.isclose(seconds, case["job_seconds"], abs_tol=1e-5),
            "wrong CI interval",
        )
        wall += seconds
        tokens += calls[-1]["output_tokens"]
        decode += calls[-1]["decode_seconds"]
    _require(
        len(arm["math"]) == 8
        and all(
            c["passed"] and c["expected"] == c["observed"] for c in arm["math"]
        ),
        "arithmetic verdicts",
    )
    successes = _passed(tools)
    return dict(
        budget=arm["budget_mib"] // 1024,
        context=arm["context"],
        peak=arm["memory"]["peak_bytes"] / 2**30,
        seconds=wall,
        jobs=240 / wall,
        speed=tokens / decode,
        passed=len(successes),
        delta=4 * (len(successes) - len(control)),
        lost=sorted(control - successes, key=int),
        gained=sorted(successes - control, key=int),
    )


def evidence(public):
    """Require matched inputs, exact host and every case before publishing a row."""
    folder = public / BASE.strip("/")
    index = _read(folder / "profiles.json", CATALOG_SHA)
    quality, tools = [
        _read(folder / (name + ".json"), index["studies"][name]["case_sha256"])
        for name in ("quality", "tools")
    ]
    _require(
        quality["models"] == tools["models"]
        and quality["host"] == tools["host"]
        and all(quality["host"][k] == v for k, v in REFERENCE.items()),
        "different model or host",
    )
    _require(
        set(quality["profiles"])
        == set(tools["profiles"])
        == set(index["profiles"])
        == set(LABELS),
        "missing profile",
    )
    control = _passed(tools["profiles"]["q4"])
    metrics = {}
    for key in LABELS:
        arm, goal = quality["profiles"][key], tools["profiles"][key]
        item = index["profiles"][key]
        _require(
            all(arm[k] == item[k] for k in ("context", "variant", "draft")),
            "weights or context mismatch",
        )
        for group, rows in ((quality, "math"), (tools, "cases")):

            def pair(name, group=group, rows=rows):
                return [
                    (x["id"], x["input_sha256"])
                    for x in group["profiles"][name][rows]
                ]

            _require(pair("q4") == pair(key), "unpaired accuracy cases")
        for job, baseline in zip(
            arm["cases"], quality["profiles"]["q4"]["cases"], strict=True
        ):
            _require(
                all(
                    job["calls"][n]["input_sha256"]
                    == baseline["calls"][n]["input_sha256"]
                    for n in (1, 5)
                ),
                "unpaired CI or report inputs",
            )
        metrics[key] = _metrics(arm, goal, control)
    return index, metrics


def _cell(label, value):
    return f'<td data-label="{label}">{value}</td>'


def _result(key, m):
    delta = (
        "Control" if key == "q4" else f"{m['delta']:+d} pp".replace("-", "−")
    )
    cells = [
        ("Engine limit", f"{m['budget']} GiB"),
        ("Sampled peak", f"{m['peak']:.2f} GiB"),
        ("Four CI jobs", f"{m['seconds']:.2f} s"),
        ("Correct jobs/min", f"{m['jobs']:.2f}"),
        ("Report tok/s", f"{m['speed']:.2f}"),
        ("Tool choices", f"{m['passed']}/25"),
        (
            "Change vs Q4",
            f'<span class="{"mm-loss" if m["delta"] < 0 else "mm-delta"}">{delta}</span>',
        ),
    ]
    return (
        f'<tr data-mm-row="{key}"><th scope="row">{LABELS[key]}<small>{m["context"]:,} tokens</small></th>'
        + "".join(_cell(*c) for c in cells)
        + "</tr>"
    )


def _choices(index):
    devices = {}
    for row in index["rows"]:
        item = index["profiles"][row["profile"]]
        devices.setdefault(row["chip"], []).append(
            {
                "ram": row["ram"],
                "cap": row["budget"],
                "profile": row["profile"],
                "context": row["context"],
                "weights": item["variant"]
                + (" + DFlash2" if item["draft"] else ""),
                "size": f"{item['weight_bytes'] / 2**30:.2f}",
                "engine": row["engine"],
                "family": row["family"],
                "reference": row["reference"],
            }
        )
    options = []
    for name, rows in devices.items():
        payload = escape(json.dumps(rows, separators=(",", ":")), quote=True)
        selected = " selected" if name == "M2 Max" else ""
        options.append(
            f'<option data-plans="{payload}"{selected}>{escape(name)}</option>'
        )
    return "".join(options)


def render(public):
    """Keep all measured profiles readable without JavaScript."""
    index, stats = evidence(public)
    date = index["studies"]["quality"]["date"]
    _require(date == index["studies"]["tools"]["date"], "study dates differ")
    body = "".join(_result(k, v) for k, v in stats.items())
    changes = "".join(
        f"<li><b>{LABELS[k]}</b> · newly wrong {', '.join(m['lost']) or 'none'} · recovered {', '.join(m['gained']) or 'none'}</li>"
        for k, m in stats.items()
        if k != "q4"
    )
    return f"""<section id="mac-matrix" class="section mac-matrix" aria-labelledby="mm-heading">
        <div class="shell">
          <p class="kicker"><span class="rule"></span>Mac guide · Source build</p>
          <h2 id="mm-heading">Which profile fits your Mac?</h2>
          <p class="section-lede wide">Choose your chip and total unified memory. See how Qwen4-35B-A3B fits, then compare speed and tool accuracy on our reference Mac.</p>
          <div class="mm-picker" hidden>
            <div class="mm-choices">
              <label>Apple silicon<select id="mm-chip">{_choices(index)}</select></label>
              <label>Unified memory<select id="mm-memory"></select></label>
            </div>
            <div class="mm-config" aria-live="polite" aria-atomic="true">
              <div class="mm-fields">
                <div><small>Weight package</small><strong id="mm-package"></strong></div>
                <div><small>Engine limit</small><strong id="mm-cap"></strong></div>
                <div><small>Weight files</small><strong id="mm-storage"></strong></div>
                <div><small>Context tokens</small><strong id="mm-context"></strong></div>
              </div>
              <p id="mm-path"></p>
              <p id="mm-status"></p>
            </div>
            <a class="text-link" id="mm-spec">Apple specifications ↗</a>
          </div>
          <div class="mm-evidence">
            <div class="mm-title"><h3>Measured on M2 Max</h3><span>38 GPU cores · 96 GiB · {date}</span></div>
            <p>One physical Mac, four engine limits. These are single-run source results, not installer benchmarks or predictions for other Macs.</p>
            <table aria-label="Reference Mac performance and tool accuracy">
              <thead><tr><th scope="col">Profile</th><th scope="col">Engine limit</th><th scope="col">Sampled peak</th><th scope="col">Four CI jobs</th><th scope="col">Correct jobs/min</th><th scope="col">Report tok/s</th><th scope="col">Tool choices</th><th scope="col">Change vs Q4</th></tr></thead>
              <tbody>{body}</tbody>
            </table>
            <p class="mm-note">Each profile passed 4/4 simulated CI workflows, 4/4 ordered JSON reports and 8/8 GSM8K questions. Report speed excludes prompt processing. CI timing includes three model calls per job.</p>
            <details>
              <summary>Where did tool accuracy change?</summary>
              <p>We graded 25 paired BFCL V4 questions for the function name and exact arguments. This local scoring rule gives each question four percentage points (pp). A positive change can still hide newly missed tasks.</p>
              <ul>{changes}</ul>
              <p>Numbers refer to the <code>multiple_</code> case IDs. The control is target-only Q4. Runtime, context and weights vary together. This small sample cannot isolate the cost of quantization or measure loss against BF16.</p>
            </details>
            <div class="mm-links">
              <a class="text-link" href="{SOURCE}/mac-hardware-matrix.md">All {len(index["rows"])} configurations</a>
              <a class="text-link" href="{BASE}quality.json">Performance cases</a>
              <a class="text-link" href="{BASE}tools.json">Tool verdicts</a>
              <a class="text-link" href="{BASE}profiles.json">Profiles and build IDs</a>
            </div>
          </div>
        </div>
      </section>"""
