"""Turn common tasks into reviewable recipes for the selected weight format."""

from evoninfer import mac_profiles
from evoninfer import paged_model as pm

WORKLOADS = {"agent": 1, "repo": 1, "edit": 1, "long": 1, "parallel": 4}


def options(facts, variant, budget, metal_limit, disk_mib):
    """Keep the operator's package, folders and budget across use cases."""
    physical = facts["host"].get("ram_bytes") or 0
    cap = min(budget, metal_limit or budget)
    metal = pm.metal_available(facts["host"])
    sparse = facts.get("sparse_rows") and facts.get("paged_metal")
    features = facts.get("reader_features", {})
    compact = sparse and features.get("prefill") and features.get("compact")
    cards = []

    def add(
        key,
        title,
        task,
        example,
        description,
        *,
        context=16384,
        kernel="auto",
        draft=False,
        reason=None,
        result=None,
    ):
        cards.append(
            dict(
                title=title,
                task=task,
                example=example,
                description=description,
                unavailable=reason,
                reference=result if not reason else None,
                reference_gib={pm.VARIANT: 12, pm.BALANCED: 24}.get(
                    variant, 72 if context == 65536 else 48
                ),
                recipe=dict(
                    workload=key,
                    context=context,
                    kernel=kernel,
                    draft=draft,
                    slots=WORKLOADS[key],
                    agent_profile="default",
                ),
            )
        )

    if variant in pm.MINIMUM and variant in facts.get("paged_variants", []):
        iq1 = variant == pm.VARIANT
        result = None
        if (
            iq1
            and compact
            and disk_mib
            and physical == 16 * pm.GIB
            and cap == 12 * pm.GIB
        ):
            result = "30.07 and 30.12 output tok/s in two runs of 24 short agent tasks with restart and reuse."
        elif not iq1 and sparse and cap == 24 * pm.GIB:
            result = "12.05 s for four short, three-turn CI tasks."
        add(
            "agent",
            "Everyday work",
            "Chat and short tasks",
            "Check the last build and summarize the failing test.",
            "Keep one conversation open for quick questions and tool calls.",
            result=result,
        )
        reason = None
        cold_mode = pm.COLD_MODE if iq1 else pm.IQ2_COLD_MODE
        _, minimum, reserve = pm.long_profile(cold_mode)
        if not sparse or (iq1 and not compact):
            reason = "Install the compatible Metal reader with Splash PLE to enable 32K."
        elif cap < minimum or physical - budget < reserve:
            reason = f"Allow {minimum // pm.GIB} GiB for the engine and leave {reserve // pm.GIB} GiB for macOS."
        elif cap < budget:
            reason = (
                "Match the engine budget to the lower Metal limit in Settings."
            )
        add(
            "repo",
            "Read a codebase",
            "Large first request",
            "Read this repository and find where billing limits are enforced.",
            "Read more text at once to shorten the wait when opening a new project.",
            context=pm.LONG_CONTEXT,
            kernel=cold_mode,
            reason=reason,
            result="45.71 s to read 27,761 code tokens. The first answer finished in 46.99 s."
            if iq1
            else "45.74–45.76 s to read 27,824 code tokens in two trials.",
        )
        if iq1:
            add(
                "edit",
                "Iterative coding",
                "Repeat edits in one project",
                "Update the retry limit, then check the change against the same files.",
                "Keep four checkpoints to reuse unchanged text in the same private session. A new project needs a full first read.",
                context=pm.LONG_CONTEXT,
                kernel=pm.BRANCH_MODE,
                reason=reason,
                result="1.02 s to reprocess an edit after reusing 27,255 tokens. First read took 48.58 s.",
            )
        else:
            add(
                "long",
                "Long conversations",
                "Keep more history",
                "Compare the decisions in these notes with last week's discussion.",
                "Smaller batches use less working memory. Expect a longer wait for the first answer.",
                context=pm.LONG_CONTEXT,
                kernel=pm.IQ2_MODE,
                reason=reason,
                result="55.33–55.87 s to process a fresh 27.7K-token prompt in two trials.",
            )
    elif variant == "MLX Q4" and facts.get("native") and metal:
        context = mac_profiles.default_context(physical, cap)
        draft = physical >= 64 * pm.GIB and cap >= 48 * pm.GIB
        add(
            "agent",
            "Everyday work",
            "Chat, tools and writing",
            "Turn these meeting notes into a detailed project report.",
            "Use DFlash2 to speed up longer answers. It needs extra weights."
            if draft
            else "Keep one conversation open for questions and tool calls.",
            context=context,
            draft=draft,
            result=(
                "53.46 s to process a fresh 27.7K-token prompt. Two follow-ups took 0.84 s combined."
                if draft and context == 32768
                else "101.27 decode tok/s on four JSON reports, excluding prompt processing."
                if draft and context == 65536
                else None
            ),
        )
        if not draft:
            return cards
        add(
            "repo",
            "Read a codebase",
            "Large input, short answers",
            "Find the failing check in this repository and explain the cause.",
            "Skip the draft model to reduce first-read time and memory use.",
            context=32768,
            result="50.59 s to read 27,761 code tokens. Two follow-ups took 1.06 s combined.",
        )
        add(
            "parallel",
            "Shared server",
            "Four conversations",
            "Let four teammates use separate conversations on this Mac.",
            "Reserve four slots. Each has a shorter context to limit memory use. Individual responses may take longer.",
            draft=True,
        )
    return cards


def selected(cards, choice):
    """Keep a manual override distinct from the preset it started from."""
    if "prompt_batch" in choice or "prefix_first_tokens" in choice:
        return None
    for card in cards:
        if not card["unavailable"] and card["recipe"].items() <= choice.items():
            return card["title"]
    return None
