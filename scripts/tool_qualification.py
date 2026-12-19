"""Apply the current first-call requirement without changing frozen BFCL grades."""

from pathlib import Path

import tool_accuracy as rubric
from check_agent_32k import require
from perf_journal import sha

# The original rubric and its SHA-256 are pinned in historical trial receipts.
# Only this policy decides whether a full cohort meets the current requirement.
PERCENT = 93
MINIMUM = (rubric.COUNT * PERCENT + 99) // 100
LEGACY_MEASURE = (
    "ec87fe7214c2f4222c08a268e7bcfc522b5d8e40c732e742f58669510d4ab045"
)


def current(totals):
    """Require the full cohort even when a partial run has enough successes."""
    return dict(
        totals,
        required=MINIMUM,
        eligible=totals["attempted"] == rubric.COUNT
        and totals["correct"] >= MINIMUM,
    )


def score(rows, expected):
    """Use the original first-response rubric and the current acceptance floor."""
    return current(rubric.score(rows, expected))


def unreachable(totals):
    """Stop a short screen only if a perfect remainder cannot qualify."""
    return totals["correct"] + totals["remaining"] < MINIMUM


def verify(rows, expected, recorded, inputs):
    """Check the recorded policy before evaluating the same grades today."""
    original = rubric.score(rows, expected)
    result = current(original)
    historical = inputs.get("measure") == LEGACY_MEASURE
    if not historical:
        require(
            inputs.get("qualification") == sha(Path(__file__)),
            "Missing or changed tool qualification policy",
        )
    require(
        recorded == (original if historical else result),
        "Invalid recorded score",
    )
    return result


def require_eligible(result):
    """Report the measured count and exact active boundary on failure."""
    require(
        result["eligible"],
        f"First calls {result['correct']}/{rubric.COUNT}, "
        f"requires {MINIMUM}/{rubric.COUNT} ({PERCENT}%)",
    )
