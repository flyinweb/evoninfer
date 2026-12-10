"""Derive historical website figures from their own labeled experimental workloads."""


def totals(trials, clock="wall_s"):
    """Pool case verdicts and time across runs without averaging rates."""
    cases = [case for trial in trials for case in trial["cases"]]
    if any(type(case["passed"]) is not bool for case in cases):
        raise ValueError("Historical case has no boolean verdict")
    passed = sum(case["passed"] for case in cases)
    seconds = sum(trial[clock] for trial in trials)
    return passed, len(cases), seconds, 60 * passed / seconds


def historical_values(read):
    """Compute previously published lab experiments independently of the release KPI."""
    data = {}
    timing = read("m2max-candidate-96-timing")
    for arm in ("fused", "stock"):
        passed, total, _, rate = totals([t[arm] for t in timing["trials"]])
        data.update(
            {
                (
                    "stock_grade_candidate" if arm == "stock" else "fused_grade"
                ): f"{passed}/{total}",
                arm + "_candidate_rate": f"{rate:.2f}",
            }
        )
    rate_gain = (
        totals([t["fused"] for t in timing["trials"]])[3]
        / totals([t["stock"] for t in timing["trials"]])[3]
        - 1
    )
    data["pooled_gain"] = f"{100 * rate_gain:.1f}"
    data["cohorts"] = len(timing["cohort_checks"])
    data["qualifying_cohorts"] = sum(
        not r["failures"] for r in timing["cohort_checks"]
    )
    quality = read("m2max-candidate-96-quality")["recurrent"]["trials"]
    passed, total, seconds, _ = totals(quality, "elapsed_s")
    data.update(
        candidate_serial_grade=f"{passed}/{total}",
        candidate_serial_tps=f"{sum(t['output_tokens'] for t in quality) / seconds:.2f}",
    )
    peers = read("macos-agent-peers")["arms"]
    for key in ("evon", "nano77cache"):
        arm = peers[key]
        first = arm["per_turn"][0]
        data[key + "_first_cache"] = (
            f"{first['cached_tokens'] // (first['calls'] - len(arm['seeds'])):,}"
        )
        data[key + "_first_prefill"] = f"{first['native_prefill_seconds']:.2f}"

    prefix = read("live-sdk-prefix")["cross_conversation_prefix"]["calls"]
    _, warm, cold = prefix
    if (
        warm["tokens"] != cold["tokens"]
        or warm["answer"] != cold["answer"]
        or cold["hit"] != 0
    ):
        raise ValueError("The historical prefix comparison is not matched")
    data.update(
        prefix_input=f"{warm['tokens']:,}",
        prefix_hit=f"{warm['hit']:,}",
        prefill_warm=f"{warm['prefill_s']:.3f}",
        prefill_cold=f"{cold['prefill_s']:.3f}",
    )
    for arm, name in (
        ("repeat", "production-agents-repeat"),
        ("first", "production-agents"),
    ):
        runs = [t["installed"] for t in read(name)["trials"]]
        passed, total, _, rate = totals(runs)
        data.update(
            {
                arm + "_rate": f"{rate:.2f}",
                arm + "_grade": f"{passed} of {total}",
            }
        )
    repeat = read("production-agents-repeat")["trials"]
    n = sum(t["stock_passed"] for t in repeat)
    stock_rate = 60 * n / sum(t["stock_wall_s"] for t in repeat)
    data.update(
        stock_control=f"{stock_rate:.2f}",
        repeat_ratio=f"{totals([t['installed'] for t in repeat])[3] / stock_rate:.2f}",
        stock_grade=f"{n} of {sum(t['installed']['jobs'] for t in repeat)}",
    )
    metal = read("qwen4-m2max")
    for arm in ("default", "embedded"):
        trials = [
            t["single"] for t in metal["initial_trials"] if t["mode"] == arm
        ]
        passed, total, seconds, rate = totals(trials)
        tokens = sum(t["output_tokens"] for t in trials)
        data.update(
            {
                arm + "_single_rate": f"{rate:.2f}",
                arm + "_tokens": tokens,
                arm + "_e2e": f"{tokens / seconds:.2f}",
                arm + "_single_grade": f"{passed} of {total}",
            }
        )
    data["extra_tokens"] = data["embedded_tokens"] - data["default_tokens"]
    four = metal["four_client_mode_0_pooled"]
    for key, field in (
        ("all_seeds", "metal_gain"),
        ("excluding_seed_with_reference_recovery", "metal_recovery_gain"),
    ):
        rates = {
            arm: 60 * r[key]["passed"] / r[key]["wall_s"]
            for arm, r in four.items()
        }
        data[field] = f"{100 * (rates['embedded'] / rates['default'] - 1):.1f}"
        if key == "all_seeds":
            for arm, rate in rates.items():
                row = four[arm][key]
                data.update(
                    {
                        arm + "_metal_rate": f"{rate:.2f}",
                        arm
                        + "_metal_grade": f"{row['passed']} of {row['requested']}",
                    }
                )
    for key, name in (
        ("short", "long-agent-short-root"),
        ("grid", "long-agent-grid"),
    ):
        passed, total, seconds, rate = totals(read(name)["trials"], "elapsed_s")
        data.update(
            {
                key + "_rate": f"{rate:.2f}",
                key + "_seconds": f"{seconds:.2f}",
                key + "_passed": passed,
                key + "_total": total,
            }
        )
    energy = read("energy-agents")
    joules = {}
    for arm in ("fused", "stock"):
        trials = [t[arm] for t in energy["trials"]]
        passed, total, seconds, _ = totals(trials)
        joules[arm] = (
            sum(t["energy"]["cpu_j"] + t["energy"]["gpu_j"] for t in trials)
            / passed
        )
        data.update(
            {
                arm + "_joules": f"{joules[arm]:.2f}",
                arm + "_energy_time": f"{seconds:.2f}",
                arm + "_energy_grade": f"{passed} of {total}",
            }
        )
    data["energy_gain"] = f"{100 * (1 - joules['fused'] / joules['stock']):.1f}"
    for arm in ("packaged", "stock"):
        bfcl = read("bfcl-" + arm)
        data["bfcl_" + arm] = (
            f"{sum(c['passed'] for c in bfcl['cases'])}/{len(bfcl['cases'])}"
        )
    bot = read("bot-workspace")
    data.update(
        bot_receipt=bot["receipt"],
        bot_time=f"{bot['turns'][0]['visible_after_s']:.2f}",
    )
    return data
