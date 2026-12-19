"""Regrade a full local tool ledger before considering a 16 GiB weight pack."""

import argparse
from pathlib import Path

import tool_accuracy as gate
import tool_qualification as policy
from agent_32k_cases import KINDS, fingerprint
from check_agent_32k import require, validate_case
from perf_journal import ROOT, load, read_receipt, sha


def grade(data, expected, inputs):
    """Verify raw responses and both separate 32K tasks under the real guard."""
    require(
        "error" not in data and data["options"] == {}, "Not a product API run"
    )
    active = data["startup"]["active"]
    guard = data["guard"]
    require(
        data["startup"]["status"] == "pass"
        and active["context"] == 32768
        and active["slots"] == 1
        and active["dflash"] is False
        and active["engine_provider"] == "llama-cpp"
        and active["weights"] == "GGUF UD-IQ1_S"
        and active["compact_prefill"] is True
        and active["prompt_microbatch"] == 2048
        and active["ple_cache_mib"] == 64
        and active["max_tokens"] == 4096
        and not guard["blocked"]
        and 0
        < guard["peak_bytes"]
        <= guard["limit_bytes"]
        == active["engine_limit_bytes"]
        == 12 << 30,
        "Reader or guard mismatch",
    )
    rows = data["tools"]
    score = policy.verify(rows, expected, data["score"], inputs)
    require(len(rows) == gate.COUNT, "Incomplete tool run")
    failures = []
    for row, (key, body, answer) in zip(rows, expected, strict=True):
        reason = gate.verdict(row, answer)
        require(
            row["input_sha256"] == fingerprint(dict(body, stream=False))
            and row["reason"] == reason,
            "Wire input or verdict mismatch",
        )
        if reason != "pass":
            failures.append((key, reason))
    print(data["name"], score["correct"], "/", gate.COUNT, failures)
    require(
        [c["kind"] for c in data["long"]] == list(KINDS), "Missing 32K tasks"
    )
    for case in data["long"]:
        validate_case(case)
    policy.require_eligible(score)


def matches_arm(command, name):
    """Match each frozen runner's actual argument order, including its default."""
    if name not in ("control", "layer", "expert", "residual"):
        return False
    prefix = [".venv/bin/python", "-u"]
    if command == prefix + ["scripts/screen_tool_policy.py", "{output}"]:
        return name == "control"
    if command == prefix + ["scripts/screen_tool_policy.py", "{output}", name]:
        return True
    return any(
        command == prefix + [f"scripts/{runner}.py", name, "{output}"]
        for runner in ("screen_mixed_tools", "screen_grounding")
    )


def check_residual(recipe, control):
    """Require exactly the 40 planned promotions over the expert control."""
    expected = {
        f"blk.{i}.ffn_down_exps.weight": (
            "IQ2_XS" if i < 24 else "IQ2_S" if i < 32 else "IQ3_XXS"
        )
        for i in range(40)
    }
    require(
        control["arm"] == "expert"
        and recipe["arm"] == "residual"
        and recipe["bytes"] - control["bytes"] == 512 << 20
        and recipe["sources"] == control["sources"]
        and recipe["refits"] == control["refits"]
        and not (control["promoted"].keys() & expected.keys())
        and recipe["promoted"] == {**control["promoted"], **expected},
        "Unplanned projection changes",
    )


def check(path):
    """Require an intact journal attempt and a matching pack identity."""
    path = path.resolve()
    require(
        path.parent.name == "attempts", "Specify a journal attempt directory"
    )
    study = path.parent.parent
    plan = study / "plan.json"
    spec = load(plan)
    status, digest = read_receipt(path, spec, sha(plan))
    if spec["workload"] == "mac16-guarded-tools-v1":
        from guarded_tool_cohort import audit as audit_guarded

        report = audit_guarded(path)
        print("Guarded first calls", report["score"])
        print("Raw negatives", report["raw_negative"])
        print("Intercepted frames", report["intercepted"])
        policy.require_eligible(report["score"])
        require(report["cohort_pass"], "Abstention or truncation gate failed")
        raise ValueError(
            "Source diagnostic only. Integrated release qualification required."
        )
    if spec["workload"] in {"mac16-mma-profile-v1", "mac16-frozen-mma-v1"}:
        if spec["workload"] == "mac16-frozen-mma-v1":
            from check_frozen_mma import audit as audit_profile
        else:
            from check_mma_profile import audit as audit_profile

        report = audit_profile(path)
        score = report["score"]
        print(f"Expert first calls {score['correct']}/{score['attempted']}")
        print("Negative cohort", report["negatives"])
        print(
            "Raw negatives including reader rejections", report["raw_negative"]
        )
        policy.require_eligible(score)
        require(report["cohort_pass"], "Abstention or truncation gate failed")
        raise ValueError(
            "Source diagnostic only. Qualify the integrated product separately."
        )
    if spec["workload"] in (
        "mac16-compiled-fields-v1",
        "mac16-serial-actions-v1",
    ):
        from check_compiled_fields import audit as check_fields

        report = check_fields(path)
        data = load(path / "cases.json")
        print("Negative cohort", report["negatives"])
        if "raw_negative" in report:
            print(
                "Raw negatives including reader rejections",
                report["raw_negative"],
            )
        grade(data, gate.cohort(), load(path / "receipt.json")["inputs_sha256"])
        require(report["cohort_pass"], "Abstention or truncation gate failed")
        raise ValueError(
            "Diagnostic only. Qualify the integrated product separately."
        )
    if spec["workload"] == "mac16-bfcl-split-v1":
        from check_split_catalogs import audit

        report = audit(path)
        raise ValueError(
            f"Split diagnostic only. {report['score']['correct']}/{gate.COUNT} exact proposals, "
            f"{report['negative']['proposed']}/{report['negative']['count']} unwanted selections. "
            "Qualification requires a first product API call and separate 32K tasks."
        )
    require(
        status == "complete"
        and digest
        and spec["workload"]
        in {"mac16-first-call-v2", "mac16-tool-guidance-v1"},
        "Unqualified journal attempt",
    )
    receipt = load(path / "receipt.json")
    data = load(path / "cases.json")
    inputs = receipt["inputs_sha256"]
    require(
        data["host"] == receipt["hardware"]
        and matches_arm(spec["command"], data["name"]),
        "Wrong arm",
    )
    for key in (
        "data",
        "answers",
        "gate",
        "grader",
        "schema",
        "grade",
        "agent_32k_cases.py",
    ):
        require(
            inputs[key] == sha(ROOT / spec["inputs"][key]),
            "Changed fixtures or evaluator",
        )
    require(
        inputs["base1"]
        == "4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee"
        and inputs["base2"]
        == "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
        "Unexpected control weights",
    )
    if data["name"] != "control":
        recipe_path = study / "recipe.json"
        recipe = load(recipe_path)
        require(
            sha(recipe_path) == inputs["recipe"]
            and recipe["sha256"] == inputs["pack"]
            and recipe["arm"] == data["name"],
            "Unreviewed weight recipe",
        )
        require(
            inputs["pack"] == data["pack_sha256"]
            and inputs["ngram"] == inputs["base2"],
            "Pack or PLE mismatch",
        )
        if data["name"] == "residual":
            control = study.parent / "mac16-mixed-expert" / "recipe.json"
            require(sha(control) == inputs["control_recipe"], "Wrong control")
            check_residual(recipe, load(control))
    grade(data, gate.cohort(), inputs)
    require(spec["workload"] == "mac16-first-call-v2", "Diagnostic only")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    try:
        check(parser.parse_args().attempt)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f"Tool qualification failed: {exc}\n")
