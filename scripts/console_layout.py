"""Measure console layout in the rendered document and verify release captures."""

REPORTED_SETUP_WIDTH = 1199


def setup_geometry(page):
    """Read the checkbox, its text and the neighboring panel in one layout pass."""
    return page.evaluate("""() => {
        const input = document.querySelector('#setup-options input[name="draft"]');
        const label = input.closest("label");
        const field = label.getBoundingClientRect();
        const control = input.getBoundingClientRect();
        const range = document.createRange();
        range.selectNodeContents(label.lastChild);
        const text = range.getBoundingClientRect();
        const centerY = control.top + control.height / 2;
        const options = label.closest("form");
        const form = options.getBoundingClientRect();
        const panel = document.querySelector(".setup-summary").getBoundingClientRect();
        const selectHeight = name => options.elements.namedItem(name).getBoundingClientRect().height;
        return {
            checkboxWidth: control.width, textWidth: text.width, textGap: text.left - control.right,
            textEnd: text.right, fieldEnd: field.right, formEnd: form.right,
            textCenterInset: Math.min(centerY - text.top, text.bottom - centerY),
            textFieldInsetY: Math.min(text.top - field.top, field.bottom - text.bottom),
            textLines: range.getClientRects().length, draftChecked: input.checked,
            draftEnabled: !input.disabled,
            hitHeight: field.height, panelGap: panel.top >= form.bottom - 1
                ? panel.top - form.bottom : panel.left - form.right,
            viewport: innerWidth, pageWidth: document.documentElement.scrollWidth,
            touch: matchMedia("(pointer: coarse)").matches,
            downloadSelectHeight: selectHeight("download_workers"),
            weightSelectHeight: selectHeight("variant")
        };
    }""")


def settings_surface(page):
    """Read the surfaces below the group title and outside the rounded cards."""
    return page.evaluate("""() => {
        const form = document.querySelector("#profile-form");
        const group = form.querySelector(".settings-group");
        const transparent = e => {
            const style = getComputedStyle(e);
            return style.backgroundColor === "rgba(0, 0, 0, 0)" && style.backgroundImage === "none";
        };
        return {
            transparentOuter: transparent(form.closest(".preferences")) && transparent(form),
            groupRadius: parseFloat(getComputedStyle(group).borderTopLeftRadius),
            groupRows: group.querySelectorAll(".setting-row").length
        };
    }""")


def check_setup(box, *, legacy_capture=False):
    """Reject stretched checkboxes, clipped labels and overlapping resource panels."""
    if not (
        12 <= box["checkboxWidth"] <= 22
        and box["textWidth"] > 0
        and 3 <= box["textGap"] <= 14
        and box["textEnd"] <= min(box["fieldEnd"], box["formEnd"]) + 1
        and box["panelGap"] >= -1
        and box["hitHeight"] >= (44 if box["touch"] else 32)
        and 0 < box["pageWidth"] <= box["viewport"]
    ):
        raise ValueError(
            f"Model setup checkbox or panel exceeds its bounds: {box}"
        )
    if legacy_capture:
        return
    download = box.get("downloadSelectHeight", 0)
    weight = box.get("weightSelectHeight", 0)
    if not (download > 0 and weight > 0 and abs(download - weight) <= 1):
        raise ValueError(
            f"Model setup select heights differ or are missing: "
            f"Download connections {download}, Weight package {weight}"
        )
    for key in ("textCenterInset", "textFieldInsetY"):
        inset = box.get(key)
        if (
            type(inset) not in (int, float)
            or not -1 <= inset <= box["hitHeight"]
        ):
            raise ValueError(
                f"Checkbox and label must share the same row inside their field: {box}"
            )


def check_unchecked_setup(box):
    """Validate the enabled Q4 option at the width reported by a Mac user."""
    check_setup(box)
    if not (
        box.get("viewport") == REPORTED_SETUP_WIDTH
        and box.get("draftChecked") is False
        and box.get("draftEnabled") is True
        and box.get("textLines") == 1
    ):
        raise ValueError(
            f"Expected a single-line, unchecked DFlash2 option at {REPORTED_SETUP_WIDTH}px: {box}"
        )


def check_settings(surface):
    """Keep the page material visible behind the individual settings groups."""
    if not (
        surface["transparentOuter"] is True
        and surface["groupRadius"] >= 8
        and surface["groupRows"] > 1
    ):
        raise ValueError(
            f"Settings must keep its transparent outer surface: {surface}"
        )
