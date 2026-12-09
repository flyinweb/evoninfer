# Playground design directions

Both shipping workspaces use **Refract Liquid Glass**, the second direction in this study. The original five-way comparison below follows a two-turn CI task. Its first panel records the earlier Apple Design interface. Open the current client captures for the implemented result. [Server](../assets/server-refract.png) · [EvonBot](../assets/bot-refract.png)

![Comparison of the five Playground designs](../assets/directions/comparison.png)

| Direction | What to try | Full-size preview and design reference |
| --- | --- | --- |
| **1. Dick Wu · Apple Design** | Continue a conversation, then open the request that produced an answer. The earlier Playground paired a docked inspector with the Mac system toolbar. | [Earlier interface](../assets/playground-conversation.png) · [Apple Design skill](https://github.com/dickwu/apple-design-skill/blob/69daa0dcb2132f74b94255eba6e001bba47d5aaf/skills/apple-design/SKILL.md) |
| **2. Meng To · Refract Liquid Glass** | Drag the inspector by its handle, or focus the handle and press an arrow key. The changing background remains visible through its edge. | [Floating inspector](../assets/directions/02-refract.png) · [Refract skill](https://github.com/MengTo/Skills/blob/main/agent-skills/ui/refract-liquid-glass/SKILL.md) |
| **3. BAMA · Mac Design** | Select the first or second request in the source list. Compare its JSON with the second request’s execution timeline. | [Trace workbench](../assets/directions/03-workbench.png) · [Mac Design skill](https://github.com/daveebbelaar/bama/blob/main/skills/design/mac-design/SKILL.md) |
| **4. Charles Wiltgen · Axiom Design** | Select a verification step. Follow the user’s request through the tool arguments and compare the final receipt. | [Guided verification](../assets/directions/04-guided.png) · [Axiom Design skill](https://github.com/CharlesWiltgen/Axiom/blob/main/axiom-codex/skills/axiom-design/SKILL.md) |
| **5. Apple · What’s New in SwiftUI** | Open the toolbar’s More menu. Narrow the window and inspect the receipt through that same menu. The study translates Apple’s adaptive toolbar guidance to the web. | [Adaptive toolbar](../assets/directions/05-adaptive.png) · [Apple’s SwiftUI session and agent skill](https://developer.apple.com/videos/play/wwdc2026/269/) |

Open [the comparison](index.html) from a local checkout to try the studies. No server or model is needed. To regenerate the four concept images and the overview from the saved live capture, install the locked development dependencies and a Playwright Chromium browser, then run `uv run --locked python scripts/render_design_directions.py`. The script also accepts `--chromium` with an existing browser executable.

## Implemented design

**EvonInfer.** A slim navigation rail leaves room for the transcript and its inspector. Expand the rail to see every label. The same material, colors, typography and mode switch apply to setup, evaluations, datasets, settings, hardware and traces. The inspector floats beside the transcript on wide windows and opens inline on a small display. Its grip supports pointer capture, arrow keys, Home and a reset button. [Fresh workspace](../assets/playground-first-run.png) · [Agent exchange](../assets/server-refract.png) · [Light appearance](../assets/server-refract-light.png) · [Memory settings](../assets/studio-settings.png)

**EvonBot.** The mode switch surrounds the upstream workspace, including its own conversation, tools, task history and approval surfaces. Model activity opens a floating inspector. Switching modes keeps the mounted EvonBot editor and its draft. [First launch](../assets/bot-welcome.png) · [Working agent client](../assets/bot-refract.png) · [Model picker](../assets/bot-model-picker.png)

**Materials.** A stationary cyan, lilac and coral field supplies the inspector rim. The curved edge samples displaced pixels from that same field. Code, controls and focus indicators render as normal document elements. The field redraws on resize or appearance changes. Dragging repaints the rim. Reduced motion suppresses the release animation. Solid surfaces, Reduce Transparency and increased contrast provide an opaque presentation. The native title bar uses AppKit. [Apple materials](https://developer.apple.com/design/human-interface-guidelines/materials) · [Light appearance](../assets/server-refract-light.png)

**Verification.** Browser tests cover streaming, persisted sessions, mobile layout, keyboard movement and switching modes. The macOS test opens the real agent editor through WKWebView and checks that a top-level navigation to its isolated origin is refused. The product screenshots show the shared web client using the reference M2 Max. [Server tests](../../tests/test_ui.py) · [EvonBot and WebKit tests](../../tests/test_bot.py)
