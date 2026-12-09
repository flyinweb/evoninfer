"""Compare full-vocabulary prefill and decode results for local Qwen4 profiles."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import tempfile
from array import array
from functools import partial
from pathlib import Path

from evoninfer import config
from evoninfer.instance import model_lease
from evoninfer.vendor.coding_multiturn import NativeSession
from evoninfer.vendor.qwen4_adapter import native_command


def snapshot(command, destination, environment, *, verify_cap=0):
    """Run in the model owner's process tree and close the child before returning."""
    destination.mkdir(parents=True, exist_ok=False)
    env = dict(environment, EVONINFER_ENGINE_OWNER_PID=str(os.getpid()))
    session = NativeSession(
        command, timeout=180, popen=partial(subprocess.Popen, env=env)
    )
    results = []
    fixtures = [
        (1, True, 8),
        (129, True, 16),
        (2053, True, 16),
        (13, False, 12),
    ]
    with session:
        for index, (length, reset, budget) in enumerate(fixtures):
            ids = [
                1000 + ((i * 37 + index * 97) % 17000) for i in range(length)
            ]
            reply = session.request(
                dict(
                    id=index + 1,
                    tokens=ids,
                    max_tokens=budget,
                    reset=reset,
                    return_logits=True,
                    verify_cap=verify_cap,
                )
            )
            item = dict(
                input_tokens=length,
                reset=reset,
                generated=reply["tokens"],
                archive_hits=reply.get("qwen4_m2max_archive_hits", 0),
                archive_misses=reply.get("qwen4_m2max_archive_misses", 0),
                embedded=reply.get("qwen4_m2max_embedded", 0),
                speculative_batches=reply["speculative_batches"],
                speculative_proposed=reply["speculative_proposed"],
                speculative_accepted=reply["speculative_accepted"],
            )
            for phase in ("prefill_logits", "final_logits"):
                values = array("f", reply[phase])
                if len(values) != 248320 or not all(map(math.isfinite, values)):
                    raise ValueError(
                        f"Invalid vocabulary logits for request {index}"
                    )
                raw = values.tobytes()
                (destination / f"{index}-{phase}.f32").write_bytes(raw)
                item[phase] = hashlib.sha256(raw).hexdigest()
            results.append(item)
    (destination / "samples.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
    return results


def compare(reference, candidate):
    """Report every changed token or FP32 word, including signed-zero differences."""
    left = json.loads((reference / "samples.json").read_text())
    right = json.loads((candidate / "samples.json").read_text())
    result = []
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        row = dict(
            input_tokens=a["input_tokens"],
            same_tokens=a["generated"] == b["generated"],
        )
        for phase in ("prefill_logits", "final_logits"):
            filename = f"{i}-{phase}.f32"
            x, y = array("f"), array("f")
            x.frombytes((reference / filename).read_bytes())
            y.frombytes((candidate / filename).read_bytes())
            xbits, ybits = (
                memoryview(x).cast("B").cast("I"),
                memoryview(y).cast("B").cast("I"),
            )
            row[phase] = dict(
                values=len(x),
                changed_words=sum(
                    k != j for k, j in zip(xbits, ybits, strict=True)
                ),
                max_abs=max(abs(k - j) for k, j in zip(x, y, strict=True)),
            )
        result.append(row)
    return result


def main():
    """Hold the regular singleton lease for the complete sequential comparison."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--verify-cap",
        type=int,
        choices=range(1, 9),
        help="Bound the verifier width, for example one row for a serial reference",
    )
    p.add_argument(
        "--adaptive-draft",
        action="store_true",
        help="Use the serving policy, including its timing-dependent verification width",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="Require every pipeline to load from the archive",
    )
    args = p.parse_args()
    target = config.model_path("target")
    command = native_command(
        args.binary,
        target,
        16384,
        knobs=config.DATA / "qwen4.json",
        draft=config.model_path("draft"),
    )
    env = dict(os.environ)
    for name in ("BUNDLE", "CAPTURE", "STRICT"):
        env.pop("EVONINFER_QWEN4_M2MAX_" + name, None)
    env.update(NANO_FUSED_RUNTIME="1", NANO_PREFIX_CACHE="1")
    env.setdefault("NANO_SESSION_SLOTS", "8")
    env.setdefault("NANO_DFLASH_FIRST_TOOL_EXACT", "1")
    env["NANO_DFLASH_DCUT"] = "1" if args.adaptive_draft else "0"
    with model_lease(target), tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        reference = snapshot(
            command, root / "reference", env, verify_cap=args.verify_cap or 0
        )
        candidate = snapshot(
            command,
            root / "candidate",
            dict(
                env,
                EVONINFER_QWEN4_M2MAX_BUNDLE=str(args.bundle.resolve()),
                EVONINFER_QWEN4_M2MAX_STRICT="1" if args.strict else "0",
            ),
            verify_cap=args.verify_cap or 0,
        )
        comparisons = compare(root / "reference", root / "candidate")
        args.output.write_text(
            json.dumps(
                dict(
                    adaptive_draft=args.adaptive_draft,
                    verify_cap=args.verify_cap or 0,
                    reference=reference,
                    candidate=candidate,
                    comparisons=comparisons,
                ),
                indent=2,
            )
            + "\n"
        )
    if not all(row["archive_hits"] for row in candidate):
        raise SystemExit("The candidate did not use the Qwen4 archive")
    if not all(
        row["same_tokens"]
        and not row["prefill_logits"]["changed_words"]
        and not row["final_logits"]["changed_words"]
        for row in comparisons
    ):
        raise SystemExit("Candidate changed a token or an FP32 logit")


if __name__ == "__main__":
    main()
