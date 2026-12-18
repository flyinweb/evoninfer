"""Test whitespace fidelity in both directions with the frozen IQ2 API client."""

import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import check_agent_32k as grade
import measure_agent_32k as study
from agent_32k_cases import fingerprint, fixture, payload, sha
from check_agent_32k import require
from perf_journal import save

from evoninfer import hardware, memory
from evoninfer.engine import gguf

STYLES = {
    "source": "",
    "contrast": (
        "When forming tool arguments, distinguish line content from indentation. "
        'Example source: "    log(x)". Without indentation: "log(x)". '
        'With indentation: "    log(x)". Follow the requested form for each string. '
        "Keep internal spaces. These examples are not part of the task."
    ),
    "first-character": (
        "Check the first character of each tool argument. If the user asks for "
        "unindented text, begin immediately with the first nonblank character "
        '(e.g. "let x = 1", never "    let x = 1"). Otherwise preserve leading '
        "whitespace exactly. Keep all internal whitespace."
    ),
    "example-edit": (
        'Example only. To rename x to y in the source line "  print(x)", '
        'the pair of arguments without indentation is ["print(x)", "print(y)"]. '
        'With indentation the pair is ["  print(x)", "  print(y)"]. '
        "Use the whitespace requested in the actual task."
    ),
}
prepare = gguf.GgufBackend.prepare_scoped


def annotated(self, body, application_id):
    """Instrument only the private worker request after the public validator."""
    prepared = prepare(self, body, application_id)
    request, extra, scope = prepared
    note = STYLES[Path(os.environ["IQ2_STUDY_STYLE"]).read_text()]
    if note and body.get("tools"):
        messages = list(request["messages"])
        index = next(i for i, m in enumerate(messages) if m["role"] == "user")
        messages.insert(index + 1, dict(role="system", content=note))
        request = dict(request, messages=messages)
        worker = self.worker()
        prompt = worker.json("/apply-template", request)["prompt"]
        length = len(
            worker.json(
                "/tokenize",
                dict(content=prompt, add_special=True, parse_special=True),
            )["tokens"]
        )
        require(
            length + body["max_tokens"] <= self.context, "Insufficient context"
        )
    return request, extra, scope


def preserve_fixture(kind):
    """Change only the requested whitespace policy for the counterexample."""
    messages, tools = fixture(kind)
    text = messages[1]["content"]
    require(
        kind == "code" and text.count("without indentation.") == 1,
        "Unexpected task",
    )
    messages[1]["content"] = text.replace(
        "without indentation.",
        "including the original four leading spaces on both lines.",
    )
    return messages, tools


def preserve_apply(kind, name, args):
    """Match a whole line in the original file. Keep all whitespace."""
    require(
        kind == "code"
        and name == "replace_line"
        and args
        == {
            "path": "services/billing/enforce.py",
            "old": "    return amount > 8371",
            "new": "    return amount >= 8371",
        },
        "wrong indented edit",
    )
    before = "def over_limit(amount):\n    return amount > 8371\n"
    result = before.replace(args["old"], args["new"])
    require(
        result == "def over_limit(amount):\n    return amount >= 8371\n",
        "wrong diff",
    )
    return {"status": "fixed", "receipt": sha(result)[:12]}


def run(client, case, persist):
    """Grade the alternate full-line contract separately from the frozen task."""
    if case["policy"] == "preserve":
        with (
            patch.object(study, "fixture", preserve_fixture),
            patch.object(study, "apply", preserve_apply),
            patch.object(grade, "apply", preserve_apply),
        ):
            study.run_case(client, case, persist)
            grade.validate_turns(
                case, fingerprint(payload("code", *preserve_fixture("code")))
            )
    else:
        study.run_case(client, case, persist)
        grade.validate_case(case)


def main(output):
    """Keep the diagnostic independent of automatic runtime guidance."""
    host = hardware.identity()
    require(
        not output.exists()
        and (host["chip"], host["gpu_cores"], host["ram_bytes"])
        == ("Apple M2 Max", 38, 96 << 30),
        "Expected reference Mac",
    )
    arm = dict(
        schema="evoninfer.iq2-spacing.v1",
        host=host,
        tier=32,
        control=False,
        simulated_ram=True,
        experimental_window=True,
        cases=[],
    )

    def persist():
        save(output, arm)

    persist()
    try:
        require(memory.pressure() == 1, "Pressure before startup")
        with tempfile.TemporaryDirectory() as root:
            style = Path(root) / "style"
            style.write_text("source")
            with (
                patch.object(study, "__file__", __file__),
                patch.dict(os.environ, IQ2_STUDY_STYLE=str(style)),
                study.server(32, False, arm) as client,
            ):
                require(
                    arm["startup"]["active"]["weights"] == "GGUF UD-IQ2_XXS",
                    "Wrong profile",
                )
                for policy in ("omit", "preserve", "agent"):
                    for name in STYLES:
                        style.write_text(name)
                        case = dict(
                            kind="agent" if policy == "agent" else "code",
                            style=name,
                            policy=policy,
                            passed=False,
                            calls=[],
                        )
                        arm["cases"].append(case)
                        persist()
                        try:
                            run(client, case, persist)
                        except Exception as exc:
                            case.update(passed=False, error=str(exc)[:140])
                        persist()
                        guard = (
                            client.get("/nano/diagnostics")
                            .raise_for_status()
                            .json()["memory_guard"]
                        )
                        arm["guard"] = guard
                        persist()
                        print(
                            policy,
                            name,
                            case["passed"],
                            case.get("error"),
                            [
                                (r.get("cached"), r.get("arguments"))
                                for r in case["calls"]
                            ],
                            flush=True,
                        )
                        require(
                            not guard["blocked"] and memory.pressure() == 1,
                            "Guard or pressure",
                        )
    except Exception as exc:
        arm["error"] = str(exc)[:140]
        persist()
        raise


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        with (
            patch.object(gguf.GgufBackend, "prepare_scoped", annotated),
            patch.object(gguf, "indentation_history", return_value=None),
        ):
            raise SystemExit(study.worker())
    main(Path(sys.argv[1]))
