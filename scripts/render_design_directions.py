"""Render the four offline design studies and the five-way comparison sheet."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/assets"
GALLERY = ROOT / "docs/design/index.html"
STUDIES = (
    ("refract", "02-refract", "Refract Liquid Glass", "Meng To"),
    ("workbench", "03-workbench", "Mac Design", "BAMA"),
    ("guided", "04-guided", "Axiom Design", "Charles Wiltgen"),
    ("adaptive", "05-adaptive", "What’s New in SwiftUI", "Apple"),
)


def main():
    """Capture each study at the same viewport and keep the live image intact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--chromium", help="Path to an installed Chromium browser"
    )
    args = parser.parse_args()
    out = ASSETS / "directions"
    out.mkdir(exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.chromium)
        page = browser.new_page(
            viewport={"width": 1300, "height": 920},
            device_scale_factor=1.25,
            reduced_motion="reduce",
        )
        failures = []
        page.on("pageerror", lambda exc: failures.append(str(exc)))
        cards = [
            (
                "01",
                "Apple Design",
                "Dick Wu · Implemented",
                ASSETS / "playground-conversation.png",
            )
        ]
        for direction, name, title, author in STUDIES:
            page.goto(f"{GALLERY.as_uri()}#{direction}")
            panel = page.locator(f"#{direction}")
            panel.screenshot(path=out / f"{name}.png", animations="disabled")
            cards.append((name[:2], title, author, out / f"{name}.png"))
        if failures:
            raise RuntimeError(f"Preview failed: {failures[0]}")
        browser_sheet = "".join(
            f"<figure><figcaption><span>{number}</span><b>{title}</b><small>{author}</small></figcaption>"
            f'<img src="{path.as_uri()}" alt="{title} preview"></figure>'
            for number, title, author, path in cards
        )
        with TemporaryDirectory() as directory:
            sheet = Path(directory) / "sheet.html"
            sheet.write_text(
                """<!doctype html><html lang="en"><meta charset="utf-8">
                <style>*{box-sizing:border-box}body{margin:0;color:#1c3033;background:#eef3f2;
                font:18px -apple-system,BlinkMacSystemFont,sans-serif}.sheet{display:grid;
                grid-template-columns:1fr 1fr;gap:22px;padding:25px;width:1520px}
                figure{margin:0;background:#fff;border:1px solid #d0dcda;border-radius:16px;
                padding:13px;min-width:0}figure:first-child{grid-row:span 2;display:flex;
                flex-direction:column;justify-content:center;background:linear-gradient(155deg,#fafffc,#daece6)}
                figcaption{display:flex;align-items:center;gap:10px;flex-wrap:wrap;
                margin:0 3px 12px}figcaption span{font:600 15px ui-monospace,monospace;color:#456a66}
                figcaption b{font-size:23px;letter-spacing:-.045em}figcaption small{margin-left:auto;
                color:#425859}img{display:block;width:100%;border-radius:8px}</style>
                <div class="sheet">"""
                + browser_sheet
                + "</div></html>",
                encoding="utf-8",
            )
            page.set_viewport_size({"width": 1520, "height": 1000})
            page.goto(sheet.as_uri())
            page.locator(".sheet").screenshot(path=out / "comparison.png")
        browser.close()


if __name__ == "__main__":
    main()
