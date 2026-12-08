"""Ten-step, deterministic inventory environment and independent state oracle."""

import json
import random
import re

from nanoagent.client import calls, tool_result, tools_for


def inventory_case(client, seed):
    """Score each turn and the final inventory against a seeded oracle."""
    rng = random.Random(seed)
    a, b, c, d = rng.sample(
        ["Alder", "Birch", "Cedar", "Elm", "Larch", "Willow"], 4
    )
    opening, middle, transfer, partial, delivery, later, forward = (
        rng.randint(30, 45),
        rng.randint(14, 22),
        rng.randint(8, 12),
        rng.randint(2, 5),
        rng.randint(5, 9),
        rng.randint(9, 13),
        rng.randint(3, 6),
    )
    tag = f"R-{rng.randrange(100000, 1000000)}"
    balances = {k: 0 for k in (a, b, c)}
    # Expectations use formulas derived from the requirements, independent of
    # the simulator's mutating methods. Only the grader sees these snapshots.
    sites = (a, b, c)
    renamed = (a, d, c)
    retained = opening - transfer + partial
    moved = middle + delivery + transfer - partial
    turns = [
        (
            f"Open this inventory handoff. Remember tag {tag} for the final audit. "
            f"Receive {opening} units at {a} and {middle} units at {b}. {c} starts empty.",
            sites,
            (opening, middle, 0),
        ),
        (
            f"Move {transfer} units from {a} to {c}.",
            sites,
            (opening - transfer, middle, transfer),
        ),
        (
            f"Receive another {delivery} units at {b}.",
            sites,
            (opening - transfer, middle + delivery, transfer),
        ),
        (
            f"Partially undo my second request. Return {partial} units from its destination "
            "to the original sender.",
            sites,
            (retained, middle + delivery, transfer - partial),
        ),
        (
            f"Rename {b} to {d}, preserving its inventory.",
            renamed,
            (retained, middle + delivery, transfer - partial),
        ),
        (
            "Move everything left at the destination of my second request into the renamed site.",
            renamed,
            (retained, moved, 0),
        ),
        (
            f"Transfer from the renamed site to {a} the number of units that the renamed "
            "site had at opening, before any later deliveries.",
            renamed,
            (retained + middle, moved - middle, 0),
        ),
        (
            f"Receive {later} units at the original destination of my second request, "
            f"then transfer {forward} of those units from there to the renamed site.",
            renamed,
            (retained + middle, moved - middle + forward, later - forward),
        ),
        (
            f"Correction: the supplier actually delivered {later - 2} units in my last "
            "request. Keep its subsequent transfer as posted. Withdraw only the excess delivery.",
            renamed,
            (retained + middle, moved - middle + forward, later - forward - 2),
        ),
        (
            'Close the ledger. Return only a JSON object with "handoff" holding the original '
            'tag and "balances" mapping all current site names to their integer balances.',
            renamed,
            (retained + middle, moved - middle + forward, later - forward - 2),
        ),
    ]

    params = {
        "site": "string",
        "from_site": "string",
        "to_site": "string",
        "new_name": "string",
        "units": "integer",
    }
    methods = {
        "inventory": ("Read all balances.", []),
        "receive": ("Add delivered units.", ["site", "units"]),
        "withdraw": (
            "Remove units, for a receipt correction.",
            ["site", "units"],
        ),
        "transfer": (
            "Move units between two sites.",
            ["from_site", "to_site", "units"],
        ),
        "rename": (
            "Rename an existing site and retain its balance.",
            ["site", "new_name"],
        ),
    }
    tools = tools_for(
        [
            dict(
                name=name,
                description=desc,
                parameters=dict(
                    type="object",
                    properties={key: dict(type=params[key]) for key in keys},
                    required=keys,
                ),
            )
            for name, (desc, keys) in methods.items()
        ]
    )

    def apply(name, args):
        if name not in methods or set(args) != set(methods[name][1]):
            raise ValueError("Unknown tool or arguments")
        existing = [
            args[key] for key in ("site", "from_site", "to_site") if key in args
        ]
        if any(site not in balances for site in existing):
            raise ValueError("Unknown site")
        units = args.get("units")
        if "units" in args and (type(units) is not int or units <= 0):
            raise ValueError("Units must be a positive integer")
        if name in ("transfer", "withdraw"):
            source = args.get("site") or args["from_site"]
            if balances[source] < units:
                raise ValueError("Insufficient stock")
            balances[source] -= units
        if name in ("receive", "transfer"):
            destination = args.get("site") or args["to_site"]
            balances[destination] += units
        if name == "rename":
            if (
                not isinstance(args["new_name"], str)
                or args["new_name"] in balances
            ):
                raise ValueError("New site name must be unused")
            balances[args["new_name"]] = balances.pop(args["site"])
        return dict(balances) if name == "inventory" else "posted"

    messages = [
        dict(
            role="system",
            content="You operate a local inventory. Execute each requested change using "
            "the tools. Do not repeat completed changes. Use brief replies.",
        )
    ]
    outcomes = []
    final_ok = False
    for turn, (prompt, names, expected) in enumerate(turns, 1):
        messages.append(dict(role="user", content=prompt))
        actions = []
        finished = False
        for step in range(3):
            msg = client.turn(messages, tools, cap=768)
            messages.append(msg)
            batch = calls(msg)
            if not batch:
                finished = True
                break
            for cid, name, args in batch:
                try:
                    if step == 2:
                        raise ValueError("Tool budget exhausted for this turn")
                    output = apply(name, args)
                except (KeyError, TypeError, ValueError) as exc:
                    output = {"error": str(exc)}
                actions.append(dict(name=name, arguments=args, output=output))
                messages.append(tool_result(cid, name, json.dumps(output)))
        target = dict(zip(names, expected, strict=True))
        if turn == len(turns) and finished:
            content = (msg.get("content") or "").strip()
            fence = chr(96) * 3
            content = re.sub(
                r"^" + fence + r"(?:json)?\s*|\s*" + fence + "$", "", content
            )
            try:
                answer = json.loads(content)
            except ValueError:
                answer = None
            final_ok = answer == dict(handoff=tag, balances=target) and all(
                type(value) is int for value in answer["balances"].values()
            )
        outcomes.append(
            dict(
                turn=turn,
                prompt=prompt,
                actions=actions,
                finished=finished,
                balances=dict(balances),
                expected=target,
                correct=finished and balances == target,
            )
        )
    return dict(
        valid=all(row["correct"] for row in outcomes) and final_ok,
        correct_turns=sum(row["correct"] for row in outcomes),
        final_audit=final_ok,
        turns=outcomes,
    )
