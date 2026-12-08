# Security policy

## Supported deployment

Version 0.1 targets a trusted operator on a single machine. The inference API and Studio bind to IPv4 loopback. A desktop client may connect to an operator-selected HTTPS server. Authentication, origin checks and per-user state protect against accidental network exposure and untrusted browser origins. A process running as the same OS user can read that user's credentials. The separate owner bearer authorizes management. Individually issued application keys authorize model listing and inference. Their secrets are returned once and stored as digests. Revocation takes effect on later requests.

## Credentials and data

- `EVONINFER_HOME` defaults to `~/.evoninfer`. Existing installations reuse the original private directory as described in the [upgrade guide](docs/development.md#upgrading-an-earlier-local-build). On creation it is mode 0700. Credential files are owner-only regular files, opened without following symlinks. Concurrent first launches converge on one key.
- Playground limits its relay to the two OpenAI generation routes and the already selected endpoint. The browser supplies no upstream URL, bearer, management path or redirect policy. cURL export uses an environment variable. Prompt and response bodies are held in window memory. Only recorded timings enter the local request journal.
- Studio exchanges a short-lived, single-use URL fragment for an HttpOnly, SameSite=Strict session cookie. The browser immediately removes the fragment. Shell navigation is origin-pinned. Ordinary workspace responses omit bearer keys. The authenticated operator can explicitly copy the local API key in Settings. A same-origin POST scoped to the local endpoint returns it for that action. The ticket-issuer credential stays in the client host.
- Dynamic content is escaped, scripts and fonts are local, and a strict content security policy prohibits inline scripts. State-changing UI requests require the custom same-origin request header. Remote-authenticated connections disable redirects.
- Tracing defaults to off. Records contain request IDs, status and whitelisted numerical measurements. A run can retain short answer excerpts and grading results. A user dataset can contain private material. The private state directory is excluded from source and release packages.
- Model loading uses local files and disables remote model code. `models fetch` is explicit and downloads pinned revisions. Temporary prefix pages use native file descriptors, integrity checks and bounded allocation. Native cache capacity changes apply under Metal headroom and memory pressure.
- Optional code grading executes only the three bundled Python exercise suites. Generated code runs in a separate macOS sandbox with a minimal environment, no network, restricted reads, process-fork denial, CPU and wall-clock limits, bounded output and monitored resident memory. Custom datasets cannot supply executable graders. The local operator must opt in. The grader assumes ordinary model-generated solutions; its score is not a tamper-proof verdict on adversarial code.
- A machine-wide kernel lock serializes evoninfer model owners across state directories and ports. Ownership checks also look for an already running compatible legacy worker. Direct launches from third-party runtimes follow their own process policy. Monitored worker exit, an idle timeout and an explicit unload action bound resource retention. [Operator and memory controls](docs/operator-guide.md)
- Desktop packages built by this repository are initially ad-hoc signed. A public macOS release requires the maintainer's Developer ID, notarization and independent installation checks.

## Reporting

Before a public repository is configured, share sensitive reports directly with the maintainer through an established private channel. When GitHub private vulnerability reporting is enabled, use **Security → Report a vulnerability**. For a report, include affected version, platform, impact and the minimum sanitized evidence needed to locate the issue. Keep credentials, model inputs, private datasets and raw launch URLs out of public issues.
