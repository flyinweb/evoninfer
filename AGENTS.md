# Release and website requirements

Every publicly downloadable EvonWork Mac build, including previews and rebuilds, requires a new run from the exact signed, stapled DMG on the reference M2 Max. Run all four frozen CI-ticket seeds. Preserve failures and per-case input fingerprints. Store the tag, source commit, DMG SHA-256, benchmark time, hardware and case records in `website/public/benchmarks/<tag>.json`.

The homepage, release comparison, mobile view and chart must use the same shipping result. Derive passing cases, pooled wall time, jobs per minute and P95 from the case records. Give experiments and historical peer runs their own labeled workload and measurement date or immutable run record. Publish a measured snapshot with its date and scope.

Edit `website/index.html.in` and run `make site-render site-lint`. A release with a missing measurement, stale page or mismatched asset fails acceptance. Before publishing the draft check the tag and final image with `scripts/site_evidence.py --tag TAG --image IMAGE`. A production Vercel build must also compare the latest public GitHub Mac release, including previews, with the measured source and asset. Verify the production alias and case ledger with `scripts/site_evidence.py --deployed` after publication. The release is complete when the live check passes.

Promote a draft with `scripts/publish_mac_site.py`. This command verifies the hosted macOS check against the exact DMG digest, attaches the website commit and case-ledger checksum to the release, deploys that revision, and verifies the public alias. The published-release workflow independently reads that receipt and checks the live deployment.
