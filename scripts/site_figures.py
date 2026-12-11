"""Build article figures from measured cases and validate their published images."""

import hashlib
import json
import struct
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import asdict, dataclass
from zlib import crc32

from score_agent_trials import pool_trials


def study_data(root):
    """Recompute the dated comparison tables from their pinned case-level evidence."""
    directory = root / "docs/evidence"

    def frozen(name, checksum):
        raw = (directory / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != checksum:
            raise ValueError(
                f"The dated article needs the original study: {name}"
            )
        return json.loads(raw)

    peers = frozen(
        "macos-agent-peers.json",
        "93ada44e3a4091af150298cb88177a5449a2b74acd45e5ccd4ec9d65f47dde3c",
    )
    native = frozen(
        "m2max-candidate-release-source-timing.json",
        "fb6d65e7d79e8832f872d36c1f11e71bc09a92acf4ce7ad5cc9fb6089ee64548",
    )
    reference = json.loads((directory / "qualified-agents.json").read_bytes())
    workload = peers["workload"]

    def peer(name):
        trials = [
            dict(
                t,
                clients=workload["clients"],
                jobs=workload["jobs_per_seed"],
                reference_lines=workload["reference_lines"],
            )
            for t in peers["arms"][name]["seeds"]
        ]
        return pool_trials(trials, reference)

    paired = [t for t in native["trials"] if t["seed"] in workload["seeds"]]

    def arm(key):
        return pool_trials([t[key] for t in paired], reference)

    return {
        "native-dec11": (
            "December 11, 2026 · Development seeds",
            [
                ("EvonInfer throughput source build", arm("fused")),
                ("nanoattention 0.3.77 · cache on", arm("stock")),
            ],
        ),
        "omlx-dec10": (
            "December 10, 2026 · MLX target and draft",
            [
                ("EvonInfer 0.1.0 packaged engine", peer("evon")),
                ("oMLX 0.8.6rc1", peer("omlx")),
            ],
        ),
        "cache-omlx-dec10": (
            "December 10, 2026 · MLX target and draft",
            [
                ("nanoattention 0.3.77 · cache off", peer("nano77")),
                ("nanoattention 0.3.77 · cache on", peer("nano77cache")),
                ("oMLX 0.8.6rc1", peer("omlx")),
            ],
        ),
        "gguf-dec10": (
            "December 10, 2026 · GGUF target and draft",
            [
                ("llama.cpp b13104", peer("llama")),
                ("Ollama 0.40.21", peer("ollama")),
            ],
        ),
    }


@dataclass(frozen=True)
class Chart:
    """The data, labels and scope printed in a single editorial illustration."""

    title: str
    subtitle: str
    unit: str
    rows: tuple
    status: bool = False
    columns: tuple = ()

    def fingerprint(self):
        """Bind the chart's input values and labels to its published bytes."""
        payload = json.dumps(
            asdict(self), sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(payload.encode()).hexdigest()


def chart_data(root):
    """Use the existing grader for peer figures and the original cases for release figures."""
    studies = study_data(root)
    charts = {}
    metrics = {
        "native-dec11": (
            "Correct agent jobs per minute",
            "Correct jobs/min",
            "correct_per_minute",
        ),
        "omlx-dec10": (
            "Waiting for the last tickets",
            "P95 ticket time (seconds)",
            "p95_job_s",
        ),
        "cache-omlx-dec10": (
            "Cache policy changes the ranking",
            "Correct jobs/min",
            "correct_per_minute",
        ),
        "gguf-dec10": (
            "Which tool calls reached a correct answer?",
            "Correct tickets out of 32",
            "passed",
        ),
    }
    for key, (title, unit, metric) in metrics.items():
        caption, arms = studies[key]
        rows = tuple(
            (
                name,
                round(r[metric], 2),
                f"{r['passed']}/{r['requested']} passed",
            )
            for name, r in arms
        )
        charts[key] = Chart(
            title, caption + " · M2 Max · 4 clients", unit, rows
        )
    evidence = root / "docs/evidence"
    credentials = json.loads(
        (evidence / "application-key-live.json").read_bytes()
    )
    charts["application-keys"] = Chart(
        "What an application key can do",
        "Local API authorization check",
        "HTTP response",
        tuple(
            (name, credentials[key], result)
            for name, key, result in (
                ("List models", "models_status", "Authorized"),
                ("Generate a reply", "generation_status", "Authorized"),
                ("Read management data", "management_status", "Forbidden"),
                ("Use the revoked key", "revoked_status", "Unauthorized"),
            )
        ),
        status=True,
    )
    release = json.loads(
        (root / "website/public/benchmarks/v0.1.0-preview.2.json").read_bytes()
    )
    charts["preview-2-ci"] = Chart(
        "Four seeds in the signed installer trial",
        "Preview 2 · 96 GiB M2 Max · 4 clients",
        "Wall time for eight tickets (seconds)",
        tuple(
            (
                f"Seed {row['seed']}",
                round(row["wall_s"], 2),
                f"{sum(c['passed'] for c in row['cases'])}/{len(row['cases'])} passed",
            )
            for row in release["trials"]
        ),
    )
    transfer = (
        root
        / "docs/performance/experiments/dflash2-http-resume/attempts/20261210T161036Z-b82c8fb6/cases.json"
    )
    trial = json.loads(transfer.read_bytes())
    arms = trial["arms"]
    if [r["workers"] for r in arms] != [1, 4, 4, 1] or any(
        r["payload_bytes"] != (64 << 20)
        or r["verified_digest"] != trial["file"]["digest"]
        or r["status"] != "complete"
        for r in arms
    ):
        raise ValueError(
            "Download figure requires four verified equal transfers"
        )
    charts["preview-3-resume"] = Chart(
        "Resuming the same 64 MiB",
        "DFlash2 weight · December 10, 2026 · four measured transfers",
        "Transfer time (seconds)",
        tuple(
            (
                f"Run {i} · {r['workers']} connection"
                + ("s" if r["workers"] != 1 else ""),
                round(r["transfer_s"], 2),
                "SHA-256 verified",
            )
            for i, r in enumerate(arms, 1)
        ),
    )
    peers = json.loads((evidence / "macos-agent-peers.json").read_bytes())
    for key, name in (
        ("llama", "llama.cpp b13104"),
        ("ollama", "Ollama 0.40.21"),
    ):
        cases = [c for s in peers["arms"][key]["seeds"] for c in s["cases"]]
        labels = {
            None: "Correct receipt",
            "ValueError: Tool selection or ticket mismatch": "Tool or ticket mismatch",
            "ValueError: Final message was not a JSON document": "Invalid final JSON",
        }
        counts = Counter({label: 0 for label in labels.values()})
        counts.update(labels[c["failure"]] for c in cases)
        charts[key + "-outcomes"] = Chart(
            name + " on the CI tool contract",
            "December 10, 2026 · GGUF · M2 Max · 4 clients",
            "Tickets out of 32",
            tuple((reason, num, "") for reason, num in counts.items()),
        )
    prefix = json.loads((evidence / "short-prefix.json").read_bytes())[
        "short_first_checkpoint"
    ][0]
    charts["short-prefix"] = Chart(
        "An exact 1,024-token checkpoint",
        "1,416-token prompt · same caller scope · Qwen4",
        "Native prefill time (seconds)",
        tuple(
            (
                name,
                round(row["prefill_s"], 2),
                f"{row['hit']:,} tokens restored",
            )
            for name, row in zip(
                (
                    "Prime shared prefix",
                    "Second question",
                    "Cold repeat of second question",
                ),
                prefix["calls"],
                strict=True,
            )
        ),
    )
    for article in sorted((root / "website/posts/comparisons").glob("*.html")):
        for table in ET.parse(article).findall(".//table[@data-figure]"):
            key = table.attrib["data-figure"]
            rows = tuple(
                tuple("".join(cell.itertext()).strip() for cell in row)
                for row in table.findall("tbody/tr")
            )
            headers = tuple(h.text for h in table.findall("thead/tr/th"))
            if (
                key in charts
                or len(headers) != 3
                or not rows
                or any(len(r) != 3 for r in rows)
            ):
                raise ValueError(f"Invalid comparison figure in {article}")
            label = (
                "Reference-Mac loader check"
                if key == "mlx-loader"
                else "Documented workflows on Mac"
            )
            charts[key] = Chart(
                table.findtext("caption"), label, "", rows, columns=headers
            )
    return charts


def check_charts(root):
    """Verify the frozen raster and all PNG checksums without a plotting dependency."""
    directory = root / "website/public/assets/figures"
    checksums = json.loads((root / "website/figure-digests.json").read_bytes())
    specs = chart_data(root)
    if set(checksums) != set(specs):
        raise ValueError("Figure registry differs from the evidence studies")
    for name, chart in specs.items():
        raw = (directory / f"{name}.png").read_bytes()
        if (
            not raw.startswith(b"\x89PNG\r\n\x1a\n")
            or hashlib.sha256(raw).hexdigest() != checksums[name]
        ):
            raise ValueError(
                f"Published figure differs from its reviewed bytes: {name}"
            )
        at, metadata = 8, {}
        while at + 12 <= len(raw):
            size, kind = struct.unpack_from(">I4s", raw, at)
            data = raw[at + 8 : at + 8 + size]
            if at + size + 12 > len(raw) or crc32(
                kind + data
            ) != int.from_bytes(raw[at + 8 + size : at + 12 + size], "big"):
                raise ValueError(f"Corrupt evidence image: {name}")
            if kind == b"tEXt":
                key, _, value = data.partition(b"\0")
                metadata[key] = value
            at += size + 12
        if metadata.get(b"EvonWorkData") != chart.fingerprint().encode():
            raise ValueError(
                f"Stale chart data for {name}. Run make site-figures."
            )
