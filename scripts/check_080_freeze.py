"""Verify the single owner-approved latency exception for the 0.8.0 freeze."""

from perf_journal import ROOT, load, sha
from qualify_adaptive_service import assess

STUDY = ROOT / "docs/performance/experiments/mac16-adaptive-release44"
AUDIT = "7ed4239399b7e141950ff28a50c04e32856ce0acf6246ab820fd11b56ba1d480"


def main():
    """Keep the original scores and require every other frozen criterion."""
    path = STUDY / "audit.json"
    result = assess(sorted((STUDY / "attempts").iterdir()))
    if sha(path) != AUDIT or result != load(path):
        raise ValueError(
            "The exception applies only to the two reviewed launches"
        )
    first, second = result["observations"]
    if not (
        first["cold_s"]["agent"] <= 44
        and first["cold_s"]["code"] == 45.99200441688299
        and second["cold_pass"]
        and all(
            row["exact_streams"] and row["increment_pass"]
            for row in (first, second)
        )
    ):
        raise ValueError("A non-exempt observation failed")
    print(
        "0.8.0 freeze accepted with one Code exception. Strict 44 s verdict remains failed."
    )


if __name__ == "__main__":
    main()
