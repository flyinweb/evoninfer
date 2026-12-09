"""Product copy for the pinned Harness client modules used by EvonBot."""

import re

# The standalone profile emits its build-time titles and locale dictionaries as
# separate Cordis modules. Only these five first-party UI modules contain product
# copy. Other modules, user documents, API data and provider names stay intact.
MODULE = re.compile(
    rb"(?m)^window\.__ModuleLoader__\.load\(\{id:[`\x22]([@/a-zA-Z0-9_.-]+)[`\x22]"
)
PRODUCT_MODULES = {
    b"@deepseek-ai/dsh-client-ui-layout",
    b"@deepseek-ai/dsh-client-ui-settings-models",
    b"@deepseek-ai/dsh-client-ui-settings-account",
    b"@deepseek-ai/dsh-client-ui-plugin-manager",
    b"@deepseek-ai/dsh-client-ui-sidebar-documentpreview",
}
PREVIEW = re.compile(
    rb"welcomeBody:`DeepSeek Harness 0\.2 is still in preview,[^`]*`"
)
NOTICE = (
    b"welcomeBody:`EvonBot works with the files in your selected workspace. "
    b"Review tool approvals before proceeding. This version uses a preview "
    b"agent runtime. Your conversations are saved on this computer.`"
)
ICON = re.compile(
    r'<link\b[^>]*href="\./(?:apple-touch-icon\.png|favicon(?:-dark)?\.svg)"[^>]*>',
    re.IGNORECASE,
)


def page(source):
    """Brand the initial document before the renderer selects a session title."""
    source = re.sub(
        r"<title>[^<]*</title>", "<title>EvonBot</title>", source, count=1
    )
    return ICON.sub("", source).replace(
        "</head>",
        '<link rel="icon" href="/_evoninfer/brand.svg" type="image/svg+xml">'
        '<link rel="stylesheet" href="/_evoninfer/harness-theme.css">'
        '<script defer src="/_evoninfer/harness-theme.js"></script></head>',
        1,
    )


def modules(source):
    """Adapt the pinned UI modules for EvonWork's branding and window layout."""
    if (
        b"DeepSeek Harness" not in source
        and b"dsh.conversation.contentWidth" not in source
    ):
        return source
    parts = []
    offset = 0
    matches = list(MODULE.finditer(source))
    for index, match in enumerate(matches):
        conversation = match[1] == b"@deepseek-ai/dsh-client-ui-conversation"
        if not conversation and match[1] not in PRODUCT_MODULES:
            continue
        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(source)
        )
        module = source[match.start() : end]
        if conversation:
            # The first drag starts at the JS default; match the 64px total
            # gutter in harness-theme.css as well as the saved-width bound.
            updated = module.replace(
                b"const CONTENT_EDGE_BUDGET=176;",
                b"const CONTENT_EDGE_BUDGET=64;",
                1,
            ).replace(
                b"return Math.max(680,Math.min(columnWidth*.64,920))}",
                b"return max}",
                1,
            )
            updated = updated.replace(
                b'"hero.headline":`Into the Unknown`',
                b'"hero.headline":`What would you like to work on?`',
                1,
            )
            if updated != module:
                parts.extend((source[offset : match.start()], updated))
                offset = end
            continue
        if b"DeepSeek Harness" not in module:
            continue
        parts.append(source[offset : match.start()])
        module = PREVIEW.sub(NOTICE, module)
        module = module.replace(
            b"DeepSeek Harness charges credits",
            b"The DeepSeek provider charges credits",
        )
        parts.append(
            module.replace(b"DeepSeek Harness 0.2", b"EvonBot").replace(
                b"DeepSeek Harness", b"EvonBot"
            )
        )
        offset = end
    if not parts:
        return source
    parts.append(source[offset:])
    return b"".join(parts)
