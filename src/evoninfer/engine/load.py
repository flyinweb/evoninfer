"""Construct an isolated native model backend from explicit local artifacts."""

import json
import os
from functools import partial

from evoninfer import config
from evoninfer.engine import backend, protocol, sessions
from evoninfer.vendor import qwen4_adapter


def create(context, maximum, effort, slots, use_draft=True):
    """Load the local tokenizer and configure one lazily started native process."""
    target = config.model_path("target")
    draft = config.model_path("draft") if use_draft else None
    binary = config.build_dir() / "native/bin/nano"
    for path in [
        binary,
        config.native_library(),
        target / "config.json",
        target / "chat_template.jinja",
        *([draft / "config.json"] if draft is not None else []),
    ]:
        if not path.is_file():
            raise ValueError(
                f"Missing {path.name} at {path}. Run evoninfer doctor for setup instructions."
            )
    if not 1 <= slots <= 8 or not 0 < maximum < context:
        raise ValueError(
            "Expected 1–8 slots and an output cap below the context length"
        )
    data = json.loads((target / "config.json").read_text())
    text = data.get("text_config", data)
    if context > text.get("max_position_embeddings", 1048576):
        raise ValueError("Requested context exceeds model limit")
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ValueError(
            "Install inference dependencies with uv sync --extra inference"
        ) from exc
    # The native target-only path exposes one resident sequence. Its checkpoint
    # snapshots and extra sequences require paired target and DFlash2 state.
    resident_slots = slots if use_draft else 1
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        NANO_FUSED_RUNTIME="1",
        NANO_SESSION_SLOTS=str(resident_slots),
        NANO_PREFIX_CACHE="1" if use_draft else "0",
    )
    os.environ.setdefault("NANO_DFLASH_FIRST_TOOL_EXACT", "1")
    if not getattr(protocol.protocol, "_evoninfer_normalized", False):
        protocol.configure_tool_parser(normalize_schema=False)
        protocol.protocol._evoninfer_normalized = True
    qwen4_adapter.base.MODEL_ID = config.MODEL
    tokenizer = AutoTokenizer.from_pretrained(
        str(target),
        local_files_only=True,
        trust_remote_code=False,
        fix_mistral_regex=False,
    )
    tokenizer.chat_template = (target / "chat_template.jinja").read_text()
    command = qwen4_adapter.native_command(
        binary, target, context, knobs=config.DATA / "qwen4.json", draft=draft
    )
    eos = data.get("eos_token_id", text.get("eos_token_id", [248046, 248044]))
    factory = partial(
        backend.LocalBackend, reasoning_effort=effort, use_draft=use_draft
    )
    return sessions.ConversationPool(
        factory,
        resident_slots,
        tokenizer,
        command,
        context,
        eos if isinstance(eos, list) else [eos],
        text.get("vocab_size", 248320),
        maximum,
        900,
        native_factory=backend.LoggedSession,
        fused=True,
    )
