# EvonWork website

The public product site lives at [evonwork.vercel.app](https://evonwork.vercel.app). Its English pages use the EvonWork client font, icon and Refract palette. The opening illustrations show EvonBot handling a task on a personal MacBook or through a shared Mac mini or Mac Studio. Visitors can name the personal bot preview in the current tab. The personal performance figure links to the measured M2 Max recurrent workload. The shared view links to private HTTPS setup for a Tailscale network. The product gallery uses [recorded client screens](../docs/assets).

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

The Vercel project is named `evonwork`. Its Git root is `website`, the output directory is `public` and the site has no build step. Push to the connected GitHub production branch, `main`, to publish. Vercel publishes the files in `public`. Model weights, local credentials and the inference service belong on the operator’s machine.
