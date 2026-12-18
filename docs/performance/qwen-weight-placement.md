# Qwen4 weight placement on small Macs

The [Unsloth deployment guide](https://unsloth.ai/docs/models/deepseek-v4.1-flash)
separates an indexed embedding table from routed experts. We tested that
distinction with the pinned Qwen4-35B-A3B weights and the EvonInfer GGUF
reader. Model support, the tokenizer and the chat template are unchanged.

## Price each part independently

The two [pinned snapshots](../../src/evoninfer/data/setup-files.json) at
revision `252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c` contain these tensor
payloads in bytes. GGUF metadata and alignment are excluded. The inventory
sums the b13104 GGUF reader's tensor byte counts for `*_exps.weight`,
`per_layer_token_embd.weight` and the remaining tensors.

| Package | Routed experts | Other tensors | PLE table |
| --- | ---: | ---: | ---: |
| UD-IQ1_S | 7,851,737,088 | 1,889,332,736 | 11,520,258,048 |
| UD-IQ2_XXS | 9,764,339,712 | 2,101,177,856 | 11,520,258,048 |

Both second shards hold exactly one IQ4_NL tensor with 160,003,584 rows of
128 elements. Including the GGUF header, both files have 11,520,258,240 bytes
and SHA-256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`.
The table stays on disk with a bounded row store. Its file size does not
determine the resident memory of the engine.

Model setup first checks the exact requested paths. For missing GGUFs it
also considers catalog entries in the same repository with the same byte
count and SHA-256. A size match only identifies a candidate. Installation
checks the pinned digest and preserves the requested shard names. It never
substitutes a different table precision or mixes different digests.

On 17 December 2026 a clean temporary library containing the IQ1_S table
required 11,876,524,128 network bytes for IQ2_XXS. Adding its first shard
reduced that value to zero. With network transfers disabled, both target
digests verified and the two table names shared one inode. The
[regression tests](../../tests/test_shared_shards.py) also exercise copy
fallback, corruption, revision changes and repository boundaries.

## Measure before adding an expert cache

We compared the current mapped Metal path with host experts and a 512 MiB
Metal bank. Both retained a 64 MiB Splash PLE store, the same exact prefix
checkpoints and IQ1_S. Each pair contains two three-call tool jobs. Totals
exclude the greeting and separate isolation replay.

| Source build on a 96 GiB M2 Max, 12 GiB guard | Direct Metal | Expert bank with route tracing |
| --- | ---: | ---: |
| Q-104 and Q-105 | 5.69 s | 16.83 s |
| Q-209 and Q-210, reversed order | 6.55 s | 16.96 s |
| Worst sampled charge | 9.98 GiB | 10.95 GiB |

All normalized answers matched and the other credential reused zero tokens.
The candidate failed both acceptance criteria. Keep direct Metal. The
candidate also recorded temporary expert routes, so this test cannot isolate
the cost of copying from the cost of tracing. The replay estimates in
`replayed_mib_per_lookup_token` are pairs of uploaded MiB and CPU-handled
MiB from the recorded small batches. Only the 512 MiB bank ran on hardware.
These data do not measure physical SSD traffic or a 16 GB Mac.

[Plan](experiments/mac16-expert-bank/plan.json) ·
[Case ledger](experiments/mac16-expert-bank/attempts/20261217T092831Z-ff887c00/cases.json) ·
[Decision](experiments/mac16-expert-bank/review.json) ·
[Prefix and PLE experiments](agent-prefix.md)

The next criterion for expert offload is evidence of repeated expert page
faults under memory pressure on a physical 16 GB Mac. Record the first
tool latency, complete job time, peak memory, swap delta and answers on the
same prompts. A lower simulated upload count alone cannot qualify a profile.
