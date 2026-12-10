# EvonWork website

The public product site lives at [evonwork.vercel.app](https://evonwork.vercel.app). Its English pages use the EvonWork client font, icon and Refract palette. Visitors can name the personal MacBook bot preview. Its performance figure links to the measured M2 Max recurrent workload. In the shared illustration, select Home, Office or Train to inspect that member’s EvonBot screen. Network restores the view of all three clients and the headless inference host. The shared view links to private HTTPS setup over Tailscale. The product gallery uses [recorded client screens](../docs/assets).

## Community feedback

The footer links to the [GitHub issue forms](https://github.com/flyinweb/evoninfer/issues/new/choose) and the stable [Discord feedback page](https://evonwork.vercel.app/discord/). The feedback draft stays in the browser until its author copies and shares it.

For the EvonWork Discord community, use one forum post per report in `#feedback`. Apply a topic tag such as Bug, Performance or Idea. Use Needs info while gathering reproduction steps. Once a GitHub issue exists, link it in the post, add a link to the public thread in the issue and mark the post Tracked. Add Fixed and the release version after verifying a fix.

The public invite opens the EvonWork `#feedback` forum. It has unlimited uses and no expiry. When rotating it, verify that the new invite opens the same forum while signed out and update [the Discord page](public/discord/index.html). The footer and the GitHub issue chooser both use that page.

## Phone navigation

On a phone, **Menu** opens the section links. Tap a product screenshot for a full-screen viewer. Swipe to change images or tap **Actual size** and pan to read a trace. **Agent lab** has a native workload picker. In **Compare**, choose one project to keep its result beside EvonWork. The Mac setup link can be shared from the phone. Product panels, individual screenshots benchmark workloads and individual project comparisons have shareable URLs, and browser Back returns to the previous view.

The browser suite covers touch navigation, history, image proportions, zoom, comparison selection and portrait and landscape layouts. For both phone engines, run these commands from the repository root.

```sh
uv run playwright install chromium webkit
uv run pytest tests/test_website.py
```


## Preview

From the repository root, run the static server and open the printed local address.

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory website/public
```

## Evidence and publication

The [qualification record](../docs/qualification.md) and linked JSON files supply the agent charts. Keep the workload, controls, passing cases and measured phases with each number. When publishing a new comparison, update the source links, values, chart bounds and [website tests](../tests/test_website.py) together. The [endpoint protocol](../docs/evaluation.md#compare-another-local-server) uses the same seeded tasks for additional servers.

The packaged comparison covers 32 tickets. The separate 96-ticket candidate result uses [four-client timings](../docs/evidence/m2max-candidate-96-timing.json) and [single-client and quality results](../docs/evidence/m2max-candidate-96-quality.json) from the [measured revision](https://github.com/flyinweb/evoninfer/tree/af65d1d49578a8fb9f6918cbbae2566b92866465). Website tests recompute the published rates from these records.

The Vercel project is named `evonwork`. Its Git root is `website`, the output directory is `public` and the site has no build step. Push to the connected GitHub production branch, `main`, to publish. Vercel publishes the files in `public`. Model weights, local credentials and the inference service belong on the operator’s machine.
