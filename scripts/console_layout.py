"""Measure console layout in the rendered document and verify release captures."""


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
        const options = label.closest("form");
        const form = options.getBoundingClientRect();
        const panel = document.querySelector(".setup-summary").getBoundingClientRect();
        const selectHeight = name => options.elements.namedItem(name).getBoundingClientRect().height;
        return {
            checkboxWidth: control.width, textWidth: text.width, textGap: text.left - control.right,
            textEnd: text.right, fieldEnd: field.right, formEnd: form.right,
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


def check_setup(box, *, require_select_heights=True):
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
    if require_select_heights:
        download = box.get("downloadSelectHeight", 0)
        weight = box.get("weightSelectHeight", 0)
        if not (download > 0 and weight > 0 and abs(download - weight) <= 1):
            raise ValueError(
                f"Model setup select heights differ or are missing: "
                f"Download connections {download}, Weight package {weight}"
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
