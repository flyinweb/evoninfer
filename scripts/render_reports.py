# /// script
# requires-python = ">=3.11"
# dependencies = ["reportlab==4.4.9"]
# ///
"""Render the two release reports with their tables and measured evidence."""

import argparse
import html
import json
import math
import re
from pathlib import Path

from reportlab import rl_config
from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    LongTable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
INK = colors.HexColor("#142b2c")
GREEN = colors.HexColor("#086754")
MUTED = colors.HexColor("#526465")
PALE = colors.HexColor("#e9f4ef")
RULE = colors.HexColor("#cddcd5")


def paragraph(text, style):
    """Represent links, emphasis and code references from the report sources."""
    value = html.escape(text)

    def link(match):
        label, url = match.groups()
        return (
            f'<a href="{url}" color="#086754">{label}</a>'
            if url.startswith("https://")
            else f'<font color="#086754">{label}</font>'
        )

    value = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", link, value)
    value = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", value)
    value = re.sub(r"`([^`]+)`", r'<font name="Courier">\1</font>', value)
    return Paragraph(value, style)


def throughput_chart(width):
    """Draw per-seed rates directly from the published paired measurements."""
    trials = json.loads(
        (ROOT / "docs/evidence/qualified-agents.json").read_text()
    )["trials"]
    height = 69 + 32 * len(trials)
    figure = Drawing(width, height)
    ink, stock, fused = INK, colors.HexColor("#839397"), GREEN
    left, right = 52, width - 28
    maximum = 4 * math.ceil(
        max(
            t[a]["correct_per_minute"]
            for t in trials
            for a in ("stock", "fused")
        )
        / 4
    )

    def label(x, y, value, font="Studio", size=8, color=ink, anchor="start"):
        figure.add(
            String(
                x,
                y,
                value,
                fontName=font,
                fontSize=size,
                fillColor=color,
                textAnchor=anchor,
            )
        )

    label(0, height - 12, "Correct CI tickets per minute", "StudioBold", 11)
    for offset, name, color in (
        (0, "Stock v0.3.75", stock),
        (93, "Integrated runtime", fused),
    ):
        figure.add(
            Rect(offset, height - 29, 9, 6, fillColor=color, strokeColor=None)
        )
        label(offset + 13, height - 29, name)
    for tick in range(0, maximum + 1, 4):
        x = left + (right - left) * tick / maximum
        figure.add(
            Line(x, 17, x, height - 39, strokeWidth=0.4, strokeColor=RULE)
        )
        label(x, 5, str(tick), size=7, color=MUTED, anchor="middle")
    for order, trial in enumerate(trials):
        y = height - 56 - 32 * order
        label(0, y - 1, str(trial["seed"]), "StudioBold", 8)
        for arm, color, shift in (("stock", stock, 5), ("fused", fused, -5)):
            value = trial[arm]["correct_per_minute"]
            length = value * (right - left) / maximum
            figure.add(
                Rect(
                    left,
                    y + shift,
                    length,
                    6,
                    fillColor=color,
                    strokeColor=None,
                )
            )
            label(left + length + 4, y + shift, f"{value:.1f}", size=7)
    return figure


def render(name, output):
    """Convert one release document and include the numerical appendix inline."""
    styles = {}
    for key, size, gap, weight, color in [
        ("title", 26, 12, "StudioBold", INK),
        ("section", 15, 8, "StudioBold", INK),
        ("body", 9.2, 6, "Studio", INK),
        ("small", 8.1, 0, "Studio", INK),
        ("head", 8.2, 0, "StudioBold", GREEN),
        ("sub", 10, 12, "Studio", MUTED),
    ]:
        styles[key] = ParagraphStyle(
            key,
            fontName=weight,
            fontSize=size,
            leading=size * 1.45,
            spaceAfter=gap,
            textColor=color,
            keepWithNext=key in ("title", "section"),
            spaceBefore=9 if key == "section" else 0,
        )
    source = (ROOT / "docs" / (name + ".md")).read_text()
    if name == "technical-report":
        qualification = (ROOT / "docs/qualification.md").read_text()
        source += "\n" + qualification.replace(
            "# Local release qualification", "## Local release qualification", 1
        )
    lines = source.splitlines()
    story = []
    width = A4[0] - 40 * mm
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line:
            continue
        if line.startswith("!["):
            path = re.search(r"\]\((.*?)\)", line)[1]
            img = Image(str(ROOT / "docs" / path))
            img.drawHeight = width * img.imageHeight / img.imageWidth
            img.drawWidth = width
            story.extend([img, Spacer(1, 5 * mm)])
        elif line.startswith("|"):
            table_lines = [line]
            while i < len(lines) and lines[i].startswith("|"):
                table_lines.append(lines[i])
                i += 1
            rows = []
            for row in table_lines:
                cells = [v.strip() for v in row.strip("|").split("|")]
                if all(re.fullmatch(r"[-: ]+", v) for v in cells):
                    continue
                rows.append(
                    [
                        paragraph(v, styles["small" if rows else "head"])
                        for v in cells
                    ]
                )
            n = len(rows[0])
            ratios = {2: (0.28, 0.72), 3: (0.24, 0.35, 0.41)}.get(
                n, tuple([1 / n] * n)
            )
            table = LongTable(
                rows,
                colWidths=[width * r for r in ratios],
                repeatRows=1,
                hAlign="LEFT",
            )
            table.setStyle(
                TableStyle(
                    [
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("BACKGROUND", (0, 0), (-1, 0), PALE),
                        ("LINEBELOW", (0, 0), (-1, -1), 0.35, RULE),
                        ("LEFTPADDING", (0, 0), (-1, -1), 6),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ]
                )
            )
            story.extend([table, Spacer(1, 3 * mm)])
        elif line.startswith("#"):
            if name == "technical-report" and line == "## Reproducible system":
                story.extend([throughput_chart(width), Spacer(1, 2 * mm)])
            heading = re.sub(r"^#+\s*", "", line)
            story.append(
                paragraph(
                    heading,
                    styles["title" if line.startswith("# ") else "section"],
                )
            )
        else:
            story.append(paragraph(line, styles["sub" if i <= 4 else "body"]))
    doc = SimpleDocTemplate(
        str(output),
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=23 * mm,
        bottomMargin=18 * mm,
        title="Nanoattention Studio " + name.replace("-", " "),
        author="Nanoattention Studio contributors",
    )

    def frame(canvas, _doc):
        canvas.saveState()
        canvas.setFillColor(GREEN)
        canvas.setFont("StudioBold", 8)
        canvas.drawString(20 * mm, A4[1] - 14 * mm, "NANOATTENTION  /  STUDIO")
        canvas.setStrokeColor(RULE)
        canvas.line(20 * mm, A4[1] - 17 * mm, A4[0] - 20 * mm, A4[1] - 17 * mm)
        canvas.setFillColor(MUTED)
        canvas.setFont("Studio", 8)
        canvas.drawString(
            20 * mm,
            10 * mm,
            "Release 0.1.0  ·  " + name.replace("-", " ").title(),
        )
        canvas.drawRightString(
            A4[0] - 20 * mm, 10 * mm, str(canvas.getPageNumber())
        )
        canvas.restoreState()

    doc.build(story, onFirstPage=frame, onLaterPages=frame)


def main():
    """Generate portable, searchable product and technical PDFs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist/reports")
    args = parser.parse_args()
    for family, file in (("Studio", "Vera.ttf"), ("StudioBold", "VeraBd.ttf")):
        path = next(
            Path(p) / file
            for p in rl_config.TTFSearchPath
            if (Path(p) / file).is_file()
        )
        pdfmetrics.registerFont(TTFont(family, str(path)))
    pdfmetrics.registerFontFamily(
        "Studio",
        normal="Studio",
        bold="StudioBold",
        italic="Studio",
        boldItalic="StudioBold",
    )
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("product-report", "technical-report"):
        render(name, args.out / (name + ".pdf"))


if __name__ == "__main__":
    main()
