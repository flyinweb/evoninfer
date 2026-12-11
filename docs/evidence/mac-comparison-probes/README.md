# Mac client and loader checks

These are functional checks on a 38-core GPU, 96 GiB M2 Max. The operating system, SDK, checkpoint hash and unabridged resolver response are in [results.json](results.json). Repeat the availability and class selection probes with the pinned local model configuration.

```sh
xcrun swift foundation-model.swift
uv run --isolated --no-project --with mlx-lm==0.32.2 python mlx-resolver.py "$NANO_TARGET_DIR/config.json"
```

For the [file-read check](clients.json), the local EvonInfer engine used Qwen4-35B-A3B Q4 with the DFlash2 draft, 32,768 tokens of context, one slot and reasoning off. Stage Pi 1.1.0 and Aider 0.86.2 before running it. Use a dedicated local server and set its owner credential in `EVONINFER_API_KEY`. From the project environment run `python read-clients.py --url http://127.0.0.1:18767/v1 --output clients.json`. The script enables traces on that server. Each client sees an isolated copy of the same randomly generated receipt. Aider receives the file as context. Pi has only its read tool. Wall times include distinct prompt lengths, call counts and model residency, so these observations do not establish a speed ranking.
