"""Render the graded Mac tickets from the same validated records as the headline."""

import csv
import io
import math
from html import escape


def csv_path(study):
    """Return the permanent export URL for one dated comparison."""
    return f"/benchmarks/comparisons/{study}.csv"


def case_csv(caption, arms):
    """Export exact seconds, grader messages and full input digests for analysis."""
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        (
            "study",
            "runtime",
            "clients",
            "seed",
            "batch_wall_s",
            "ticket",
            "input_sha256",
            "passed",
            "ticket_wall_s",
            "grader_error",
        )
    )
    for name, result in arms:
        for seed in result["seeds"]:
            for case in seed["cases"]:
                writer.writerow(
                    (
                        caption,
                        name,
                        4,
                        seed["seed"],
                        seed["wall_s"],
                        case["index"],
                        case["input_sha256"],
                        str(case["passed"]).lower(),
                        case["wall_s"],
                        case["failure"] or "",
                    )
                )
    return out.getvalue()


def table(caption, columns, rows):
    """Keep the row label attached to its cells in visual and screen-reader layouts."""
    headings = "".join(f'<th scope="col">{escape(c)}</th>' for c in columns)
    body = []
    for label, *cells in rows:
        values = "".join(f"<td>{escape(str(c))}</td>" for c in cells)
        body.append(
            f'<tr><th scope="row">{escape(str(label))}</th>{values}</tr>'
        )
    return (
        f'<div class="study-table" role="region" aria-label="{escape(caption, quote=True)}" tabindex="0">'
        f"<table><caption>{escape(caption)}</caption><thead><tr>{headings}</tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table></div>"
    )


def casebook(study, caption, arms):
    """Expose each seeded batch and every verdict, including the failed tickets."""
    seeds = sorted(s["seed"] for s in arms[0][1]["seeds"])
    batches = []
    for seed in seeds:
        batch_rows = []
        tickets = []
        for name, result in arms:
            sample = next(s for s in result["seeds"] if s["seed"] == seed)
            cases, elapsed = sample["cases"], sample["wall_s"]
            passed = sum(c["passed"] for c in cases)
            seconds = sorted(c["wall_s"] for c in cases)
            tail = seconds[math.ceil(len(seconds) * 0.95) - 1]
            batch_rows.append(
                (
                    name,
                    f"{passed}/{len(cases)}",
                    f"{elapsed:.2f}",
                    f"{60 * passed / elapsed:.2f}",
                    f"{tail:.2f}",
                )
            )
            for c in cases:
                tickets.append(
                    (
                        name,
                        c["index"],
                        c["input_sha256"][:12],
                        f"{c['wall_s']:.2f}",
                        c["failure"] or "Passed",
                    )
                )
        batches.append(
            table(
                f"Seed {seed}",
                (
                    "Runtime",
                    "Passed",
                    "Batch wall (s)",
                    "Correct jobs/min",
                    "P95 (s)",
                ),
                batch_rows,
            )
        )
        details = table(
            f"Ticket records for seed {seed}",
            (
                "Runtime",
                "Ticket",
                "Input SHA-256 prefix",
                "Wall (s)",
                "Verdict",
            ),
            tickets,
        )
        batches.append(
            f'<details class="case-tickets"><summary>Inspect the {len(tickets)} verdicts for seed {seed}</summary>{details}</details>'
        )
    return (
        '<div class="casebook"><p>'
        + escape(caption)
        + ". Four callers share one M2 Max. Each batch contains eight tickets. "
        "P95 uses the nearest rank and includes failed tickets. At eight samples it equals the slowest ticket. "
        "The CSV includes full fingerprints and unrounded times.</p>"
        f'<p><a class="text-link" href="{csv_path(study)}" download>Download the ticket CSV</a></p>'
        + "".join(batches)
        + "</div>"
    )
