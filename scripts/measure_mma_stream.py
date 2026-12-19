"""Capture untrimmed generated content in the isolated, synthetic 32K study."""

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import httpx
import measure_guarded_mma as guarded
import measure_mma_reference as reference
from check_agent_32k import require
from measure_frozen_mma import verify_reference


def capture(ask):
    """Observe only content deltas. Keep the existing API caller and timer."""
    original = httpx.Response.iter_lines

    def observed(client, body, row):
        content = []

        def lines(response):
            for line in original(response):
                if line.startswith("data: ") and line != "data: [DONE]":
                    for choice in json.loads(line[6:]).get("choices", []):
                        text = choice["delta"].get("content")
                        if text is not None:
                            require(
                                isinstance(text, str), "Invalid content delta"
                            )
                            content.append(text)
                yield line

        try:
            with patch.object(httpx.Response, "iter_lines", lines):
                result = ask(client, body, row)
        finally:
            row["wire_text"] = "".join(content)
        require(
            result[0] == row["wire_text"].strip(), "Stream changed in transit"
        )
        return result

    return observed


def run(path, arm):
    """Use identical observation for original and guarded readers."""
    warm = reference.warm
    require(arm in ("reference", "guarded"), "Unknown arm")
    with patch.object(warm.study.study, "ask", capture(warm.study.study.ask)):
        if arm == "guarded":
            guarded.run(path)
            return
        verify_reference()
        with (
            patch.dict(os.environ, AX03_STABLE="mma"),
            patch.object(warm.study, "__file__", warm.__file__),
            patch.object(warm.study.screen_mac16, "server", reference.isolated),
        ):
            warm.study.run(path, 2048)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
