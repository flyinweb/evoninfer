# Retry with fixed fixture correlation IDs

All normalized answers, prefix counts and advisor routing fingerprints
matched in the first crossover, but request hashes diverged immediately
after the first tool call. The harness replayed a server-generated call ID
in both the assistant message and tool response. Validate the original
call ID, function and arguments, then assign a deterministic per-ticket ID
to both sides of that synthetic replay. Compare complete request hashes
again without relaxing any acceptance rule. Use the same controls, reversed
order, workload and metrics as the original plan. Keep the failed attempt.
