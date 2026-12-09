# Playground design directions

The five views follow one local agent task. The user asks for the status of CI run `Q-104`. The model calls `read_ci_run`, receives a fixture observation and returns `passed` with receipt `ev-104-cedar`. The selected design is the running evoninfer client. The four alternatives are original, offline interface studies informed by the listed guidance.

![Comparison of the five Playground designs](../assets/directions/comparison.png)

| Direction | What to try | Full-size preview and design reference |
| --- | --- | --- |
| **1. Dick Wu · Apple Design** | Continue a conversation, then open the request that produced an answer. The shared Playground has a docked inspector and the Mac app adds a system toolbar. | [Running client](../assets/playground-conversation.png) · [Apple Design skill](https://github.com/dickwu/apple-design-skill/blob/69daa0dcb2132f74b94255eba6e001bba47d5aaf/skills/apple-design/SKILL.md) |
| **2. Meng To · Refract Liquid Glass** | Drag the inspector by its handle, or focus the handle and press an arrow key. The changing background remains visible through its edge. | [Floating inspector](../assets/directions/02-refract.png) · [Refract skill](https://github.com/MengTo/Skills/blob/main/agent-skills/ui/refract-liquid-glass/SKILL.md) |
| **3. BAMA · Mac Design** | Select the first or second request in the source list. Compare its JSON with the second request’s execution timeline. | [Trace workbench](../assets/directions/03-workbench.png) · [Mac Design skill](https://github.com/daveebbelaar/bama/blob/main/skills/design/mac-design/SKILL.md) |
| **4. Charles Wiltgen · Axiom Design** | Select a verification step. Follow the user’s request through the tool arguments and compare the final receipt. | [Guided verification](../assets/directions/04-guided.png) · [Axiom Design skill](https://github.com/CharlesWiltgen/Axiom/blob/main/axiom-codex/skills/axiom-design/SKILL.md) |
| **5. Apple · What’s New in SwiftUI** | Open the toolbar’s More menu. Narrow the window and inspect the receipt through that same menu. The study translates Apple’s adaptive toolbar guidance to the web. | [Adaptive toolbar](../assets/directions/05-adaptive.png) · [Apple’s SwiftUI session and agent skill](https://developer.apple.com/videos/play/wwdc2026/269/) |

Open [the comparison](index.html) from a local checkout to try the studies. No server or model is needed. To regenerate the four concept images and the overview from the saved live capture, install the locked development dependencies and a Playwright Chromium browser, then run `uv run --locked python scripts/render_design_directions.py`. The script also accepts `--chromium` with an existing browser executable.

## Implemented design

**Conversation.** The landing view offers working Agent, Code and GSM8K tasks. Sending begins a continuing transcript. Send and Stop sit beside the input mode control. Each request has its own request body, raw output and trace. The desktop layout puts that inspector beside the conversation. Small windows open it on demand. **Inspector** and **Option-Command-0** control the panel. Escape returns focus to the toggle when the inspector has focus.

**Materials.** The system draws the Mac title bar and its two AppKit toolbar items. The browser and embedded workspace use translucent navigation and control groups over a static color field. The transcript and code use solid reading surfaces. The ribbon is a cached drawing. It does not repaint on each generated token. Light and dark follow the system. **Settings → Appearance → Control surfaces** can also select solid workspace controls across launches. The operating system controls the native title bar. [Apple’s materials guidance](https://developer.apple.com/design/human-interface-guidelines/materials) · [Adopting Liquid Glass](https://developer.apple.com/documentation/technologyoverviews/adopting-liquid-glass) · [Dark appearance](../assets/playground-dark.png)

**Verification.** Browser tests exercise draft entry, streamed text, both inspector layouts, the native command’s keyboard equivalent, saved appearance and session restoration. A separate AppKit smoke test activates both standard toolbar items and checks their events in an actual WKWebView. The live screenshots were captured on the 96 GiB M2 Max on December 9, 2026, with an isolated Studio library. The hardware and timing figures describe that capture. [Browser coverage](../../tests/test_ui.py) · [Native coverage](../../desktop/tests/workspace_toolbar.m)
