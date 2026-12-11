"""Render reproducible editorial charts. Run through make site-figures."""

import hashlib
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from site_figures import chart_data  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BACKGROUND, TEXT, MUTED = "#161d28", "#edf4f8", "#c1cddb"
COLORS = ("#95dad5", "#b7a5df", "#efbd98", "#9bb8e0")


def draw(chart, destination):
    """Make a zero-based measured chart or a categorical HTTP outcome figure."""
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BACKGROUND)
    fig.text(0.06, 0.91, chart.title, fontsize=23, weight="bold", color=TEXT)
    fig.text(0.06, 0.84, chart.subtitle, fontsize=13, color=MUTED)
    if chart.columns:
        columns = (0.06, 0.35, 0.66)
        for x, heading in zip(columns, chart.columns, strict=True):
            fig.text(
                x, 0.69, heading, fontsize=13, color=COLORS[0], weight="bold"
            )
        for i, row in enumerate(chart.rows):
            y = 0.56 - 0.155 * i
            for x, cell in zip(columns, row, strict=True):
                fig.text(
                    x,
                    y,
                    "\n".join(textwrap.wrap(cell, 22)),
                    fontsize=16,
                    va="top",
                    color=TEXT,
                )
    elif chart.status:
        for i, (label, http, outcome) in enumerate(chart.rows):
            y = 0.68 - 0.145 * i
            fig.text(0.07, y, label, fontsize=19, color=TEXT)
            fig.text(
                0.54,
                y,
                f"HTTP {http}",
                fontsize=19,
                family="monospace",
                color=COLORS[0] if http == 200 else COLORS[2],
            )
            fig.text(0.76, y, outcome, fontsize=16, color=MUTED)
    else:
        ax = fig.add_axes([0.315, 0.20, 0.54, 0.52], facecolor=BACKGROUND)
        values = [r[1] for r in chart.rows]
        top = max(max(values), 1)
        tickets = chart.unit.endswith("out of 32")
        ax.set_xlim(0, 32 if tickets else top * 1.2)
        for i, value in enumerate(values):
            ax.barh(
                i, value, color=COLORS[i % len(COLORS)], height=0.34, zorder=2
            )
            display = f"{value:.2f}" if isinstance(value, float) else str(value)
            ax.annotate(
                display,
                (value, i),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=16,
                weight="bold",
                color=TEXT,
            )
        labels = [
            "\n".join(textwrap.wrap(label, width=26))
            + ("\n" + detail if detail else "")
            for label, _, detail in chart.rows
        ]
        ax.set_yticks(range(len(labels)), labels, fontsize=13, color=TEXT)
        ax.set_ylim(len(labels) - 0.45, -0.55)
        ax.xaxis.set_major_locator(
            MaxNLocator(
                nbins=5, integer=all(isinstance(v, int) for v in values)
            )
        )
        if tickets:
            ax.set_xticks([0, 8, 16, 24, 32])
        ax.tick_params(axis="both", length=0, colors=MUTED, pad=10)
        ax.grid(axis="x", color="#384355", linewidth=0.75, zorder=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel(chart.unit, color=MUTED, fontsize=13, labelpad=10)
    fig.savefig(
        destination,
        metadata={"Software": "EvonWork", "EvonWorkData": chart.fingerprint()},
    )
    plt.close(fig)


def main():
    """Write chart files and digests consumed by the dependency-free publication gate."""
    directory = ROOT / "website/public/assets/figures"
    directory.mkdir(parents=True, exist_ok=True)
    digests = {}
    for name, chart in chart_data(ROOT).items():
        path = directory / f"{name}.png"
        draw(chart, path)
        digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (ROOT / "website/figure-digests.json").write_text(
        json.dumps(digests, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
