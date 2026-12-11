# EvonWork website

The public product site lives at [evonwork.vercel.app](https://evonwork.vercel.app). Its English pages use the EvonWork client font, icon and Refract palette. Visitors can name the personal MacBook bot preview. Its performance figure links to the best fully correct two-seed recurrent run measured on the reference M2 Max. Mac runtimes opens on the same single-client record. Its four-client chart and comparison table show the best fully correct matched configuration and name the exact build. Downloadable installer measurements are linked beside the chart. In the shared illustration, select Home, Office or Train to inspect that member’s EvonBot screen. Network restores the view of all three clients and the headless inference host. The shared view links to private HTTPS setup over Tailscale. Its Server Usage screenshot shows two named keys with one request generating and another queued on the same Mac. The product gallery uses [recorded client screens](../docs/assets).

## Community feedback

The footer links to the [GitHub issue forms](https://github.com/flyinweb/evoninfer/issues/new/choose) and the stable [Discord feedback page](https://evonwork.vercel.app/discord/). The feedback draft stays in the browser until its author copies and shares it.

For the EvonWork Discord community, use one forum post per report in `#feedback`. Apply a topic tag such as Bug, Performance or Idea. Use Needs info while gathering reproduction steps. Once a GitHub issue exists, link it in the post, add a link to the public thread in the issue and mark the post Tracked. Add Fixed and the release version after verifying a fix.

The public invite opens the EvonWork `#feedback` forum. It has unlimited uses and no expiry. When rotating it, verify that the new invite opens the same forum while signed out and update [the Discord page template](discord.html.in). The footer and the GitHub issue chooser both use that page.

## Publish an article or release note

Write one English HTML fragment in `website/posts/<category>/<slug>.html`. The filename determines the permanent URL. Start with an `article` element with an ISO calendar `date`, one `h1`, a `p class="dek"` summary and descriptive `h2` sections. Use well-formed markup and link to the source that supports each measured or product-specific claim. Local screenshots need descriptive alt text. The generated pages use ordinary links and are readable with JavaScript disabled.

| Category | What to publish |
| --- | --- |
| `comparisons` | A dated comparison with hardware, exact builds and weights, workload, concurrency, correctness and limits. Use a named study table backed by the case ledger when reporting rates. |
| `best-practices` | A task that works entirely on the Mac after provisioning. State what to transfer before disconnecting, which files and permissions the task uses, how to run it locally and how to recognize success or failure. |
| `releases` | One article per public Mac tag, including previews. Use the exact tag as the slug. Explain the change, upgrade steps and qualification for that build. Include its GitHub release link and a `ul class="changes"` with concise, user-visible changes. |

Prepare the release article with the installer qualification and use the intended GitHub publication date in UTC. If the draft moves to a different UTC day, update its date and render again before promotion. The web changelog and the marked release history in the repository's `CHANGELOG.md` both come from the article's change list. The [Preview 3 source](posts/releases/v0.1.0-preview.3.html) is a complete example.

Run `make site-render site-lint` and commit the sources and generated files together. Review the homepage, article and changelog in the local preview. Lint checks every qualified tag, verifies the archived study tables and detects stale or orphan pages. Production also compares the version history with GitHub. The publication command reads back the public pages, stylesheet, sitemap and release evidence.

### Evidence figures and discovery

Give each article one primary `figure class="evidence"` with a local image, its intrinsic width and height, descriptive alt text and a visible source link in the caption. Use the matching tagged client capture or the actual study data. For workflows described by another project, cite its own documentation and show the verification a Mac operator can perform. A local model-load failure receives its own evidence label. Retain explicit build, client count, weights and denominator wherever a performance figure appears.

Run `make site-figures` after changing chart inputs. It renders measured charts and sources the workflow diagrams from the articles’ HTML tables. Commit the PNGs and reviewed image digests. Production validates each image against its input fingerprint and checksum using the Python standard library. The Mac application and Vercel build have no plotting dependency.

The article figure, archive thumbnail, social card and structured image record all use the same asset. Every article has a permanent URL, a byline, a publication day, section anchors and linked sources. Set `published` explicitly when backfilling an older release and set `modified` for a later substantive revision. The image sitemap, blog RSS feed and plain-text reading index at `/llms.txt` follow the same records. The public site works with JavaScript disabled. Search Console and Bing Webmaster Tools can be used to observe indexing and citations after publication. [Google’s guidance for AI search](https://developers.google.com/search/docs/fundamentals/ai-optimization-guide) · [Google article markup](https://developers.google.com/search/docs/appearance/structured-data/article) · [Bing AI Performance](https://blogs.bing.com/webmaster/2026/2/Introducing-AI-Performance-in-Bing-Webmaster-Tools-Public-Preview)

## Phone navigation

On narrow screens, article charts display the original values, units and verdicts as selectable text. Comparison diagrams show the corresponding table cells in reading order. Both layouts use the same study records and link to the full-size figure.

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

For EvonWork 0.2.0 and later, create the product gallery using the final
stapled disk image and a disposable workspace. The capture opens the bundled
Work client, exercises a local engine restart and verifies API usage for
two separately named keys.

```sh
uv run --locked python scripts/capture_mac_release.py --tag TAG --image IMAGE --target TARGET_DIR --draft DRAFT_DIR --output website/public/assets/releases/TAG
make site-render release-lint
```

Embed the Work, Server and Usage images in the release article, the marked
Mac download section of the default-branch README and the GitHub release
body. The publisher checks their hashes and the production URLs.

Daily releases qualify the exact signed and stapled image on a Mac with the configured weights available and the model owner idle. Stop the local serving instance for the brief check if it holds the model lease. The command opens the offline workspace, starts the packaged engine, lists the model, verifies a complete stream and grades one agent tool round trip. It writes `website/public/releases/TAG.json`. Run it from a checkout with both release source commits available.

```sh
uv run --locked python scripts/qualify_mac_release.py --image IMAGE --tag TAG --target TARGET_DIR --draft DRAFT_DIR
make site-render site-lint
```

The download follows the newest qualified build. Timing panels continue to name the actual measured installer. The daily receipt binds both original ledgers, the signed image digest and the native build inputs. The download entry indicates whether those inputs match. If they change, start a performance study before attributing a new speed to the build. Visual, client and sharing changes can ship through this daily lane.

For an independent performance study, run the four frozen seeds on the final stapled installer with `scripts/measure_release_site.py --image IMAGE --tag TAG --source COMMIT --target TARGET_DIR --draft DRAFT_DIR --output website/public/benchmarks/TAG.json`. The reference machine is the 96 GiB, 38-GPU-core M2 Max. Each seed starts with fresh service and cache state. The fixture grader and model locks verify each input.

Edit `website/index.html.in`. Run `make site-render site-lint` and commit the release evidence and generated HTML. Download links resolve to the qualified artifact. Each timing links to its measured artifact. Register frozen paired performance reports in `four-client-profiles.json`. Each report must match the published hardware, weights, settings and all 32 canonical input fingerprints. The chart and table use the same source for each runtime. The primary number is the measured record for two complete, fully correct single-client conversations. Repeat both seeds on the final installer using the same measurement command with `--workload recurrent --output website/public/benchmarks/recurrent/TAG.json`. The page shows the winning profile and date, a link to the latest signed repeat including failures, and the fastest individual 16-ticket seed. The four-client CI rate remains independently labeled. Each peer retains its measurement date. The rate is 60 times the number of correct jobs divided by the sum of seed wall times.

The packaged comparison covers 32 tickets. The historical single-client experiment used 32 recurrent jobs with history hints. The separate 96-ticket candidate result uses [four-client timings](../docs/evidence/m2max-candidate-96-timing.json) and [single-client and quality results](../docs/evidence/m2max-candidate-96-quality.json) from the [measured revision](https://github.com/flyinweb/evoninfer/tree/af65d1d49578a8fb9f6918cbbae2566b92866465). Website tests recompute the published rates from these records.

The Vercel project is `evonwork`, with Git root `website`, repository files outside that directory enabled, and output directory `public`. Every build runs the evidence lint. Production also queries the public GitHub Releases API and verifies that the newest released Mac installer, including previews, matches its qualification by source revision, SHA-256 and byte count. A failed check stops deployment and preserves the existing website. After deployment run `python3 scripts/site_evidence.py --deployed` against the production alias.

To promote a tested draft, run `python scripts/publish_mac_site.py --tag TAG --image IMAGE --run-id RUN_ID` from the committed website revision. This is the release entry point. It requires a successful hosted macOS verification carrying the exact DMG digest, checks the measured case records, verifies GitHub asset metadata, publishes the draft and deploys the same website revision to Vercel. It completes after a byte-for-byte readback of the production homepage and ledger. The command can be retried after a deployment outage without publishing a second release.

For updater-enabled releases the same gate verifies the Ed25519 signature of the appcast with the client’s public key. The local promotion also verifies the enclosure signature over the exact DMG bytes. A separate published-release check verifies the website receipt and reads the production feed, case ledger and page. It can be run again using **Website release evidence → Run workflow → Published tag**.

For website-only changes to an already public installer, use `--website-only` on the same promotion command. The latest tag, source, signed download, recorded evidence and macOS verification run must still match the release receipt. The deployed-page check additionally verifies the latest single-client case ledger. To verify the new layout independently, dispatch **Website release evidence** on the exact site revision and specify the public release tag.
