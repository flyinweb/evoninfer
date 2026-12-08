# Security policy

## Supported deployment

Version 0.1 targets a trusted operator on a single machine. The inference API and Studio bind to IPv4 loopback. A desktop client may connect to an operator-selected HTTPS server. Authentication, origin checks and per-user state protect against accidental network exposure and untrusted browser origins. A process running as the same OS user can read that user's credentials. A shared bearer key authorizes both inference and management.

## Credentials and data

- `NANOAGENT_HOME` defaults to `~/.nanoagent`. On creation it is mode 0700. Credential files are owner-only regular files, opened without following symlinks. Concurrent first launches converge on one key.
- Studio exchanges a short-lived, single-use URL fragment for an HttpOnly, SameSite=Strict session cookie. The browser immediately removes the fragment. Shell navigation is origin-pinned. The browser receives neither the inference key nor the ticket-issuer credential.
- Dynamic content is escaped, scripts and fonts are local, and a strict content security policy prohibits inline scripts. State-changing UI requests require the custom same-origin request header. Remote-authenticated connections disable redirects.
- Tracing defaults to off. Records contain request IDs, status and whitelisted numerical measurements. A run can retain short answer excerpts and grading results. A user dataset can contain private material. The private state directory is excluded from source and release packages.
- Model loading uses local files and disables remote model code. `models fetch` is explicit and downloads pinned revisions. Temporary prefix pages use native file descriptors, integrity checks and bounded allocation. Native cache capacity changes apply under Metal headroom and memory pressure.
- Optional code grading executes only the three bundled Python exercise suites. Generated code runs in a separate macOS sandbox with a minimal environment, no network, restricted reads, process-fork denial, CPU and wall-clock limits, bounded output and monitored resident memory. Custom datasets cannot supply executable graders. The local operator must opt in. The grader assumes ordinary model-generated solutions; its score is not a tamper-proof verdict on adversarial code.
- Desktop packages built by this repository are initially ad-hoc signed. A public macOS release requires the maintainer's Developer ID, notarization and independent installation checks.

## Reporting

Before a public repository is configured, share sensitive reports directly with the maintainer through an established private channel. When GitHub private vulnerability reporting is enabled, use **Security → Report a vulnerability**. For a report, include affected version, platform, impact and the minimum sanitized evidence needed to locate the issue. Keep credentials, model inputs, private datasets and raw launch URLs out of public issues.
