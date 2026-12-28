"""Generate public gateway state and verify a submitted execution plan.

Only the job, request and available schemas determine the state. No answer,
partition or source identifier is used. All times and costs are integers.
"""

import random

from benchmark.harness.data import digest

RULES = {
    "bfcl-arguments": "bind: one function. fields maps each argument to [wire tag, read credits]. For supplied keys only, return [ascending list of tags, billed credits]. Bill overhead plus the sum of field credits, rounded UP to a multiple of block.",
    "bfcl-router": "route: choose one function. Each provider row is [zone, cost per supplied key, setup cost, latency ms]. Exclude latency above limit. Price = setup + rate times number of supplied keys. Return [cheapest provider ID, cheapest backup ID in a DIFFERENT zone from primary]. Break price ties by lower ID. IDs are 1-based row numbers.",
    "bfcl-parallel": "batch: schedule all calls in your proposed order. Lanes start at ready times. A call with k argument keys takes overhead + k * lane rate. Assign it to the lane that would FINISH it earliest, breaking ties by lower lane ID. Update its ready time. Return [list of 1-based lane IDs in call order, latest finish time among scheduled calls].",
    "bfcl-relevance": "gate: separately preflight access, even if you decline the tool. Workspace rows are [scope, expiry minute, quota, reserved units]. Eligible if scope matches need or is *, expiry > now and quota > reserved. Return [ascending eligible 1-based row IDs, sum of quota minus reserved over eligible rows].",
    "api-bank-dialogue": "dialogue: resolve the session's effective settings for the next API request. Start from defaults. Apply only committed patches in ascending revision order, ignoring drafts. A null resets that field alone to its default. Return [region, timeout in milliseconds].",
    "when2call-clarify": "triage: route your chosen action. Desk rows are [supported action or *, opens at minute of day, closes at minute of day, queue minutes]. Each day start service at max(now, open) + queue, allowed only strictly before close. If too late today, use tomorrow at open + queue. Return [1-based ID of the eligible desk with earliest service, minutes until service]. Break ties by lower ID. A day has 1440 minutes.",
}
MODES = dict(
    zip(RULES, ("bind", "route", "batch", "gate", "dialogue", "triage"), strict=True)
)


def context(task, question, tools):
    rng = random.Random(digest(["instinct-gateway", task, question, tools]))
    rand = rng.randint
    if task == "bfcl-arguments":
        names = sorted(tools[0]["parameters"]["properties"])
        tags = rng.sample(range(1, 64), len(names))
        return {
            "fields": {k: [v, rand(2, 18)] for k, v in zip(names, tags, strict=True)},
            "overhead": rand(2, 12),
            "block": rng.choice([4, 5, 8, 10]),
        }
    if task == "bfcl-router":
        limit = rand(80, 160)
        zones = ["east", "east", "west", "west", "north", "north"]
        providers = [[z, rand(1, 9), rand(1, 24), rand(30, limit)] for z in zones]
        # One provider above the SLA and at least two eligible zones.
        providers[rand(0, 5)][3] = limit + rand(1, 32)
        rng.shuffle(providers)
        return {"limit": limit, "providers": providers}
    if task == "bfcl-parallel":
        return {
            "ready": [rand(0, 21) for _ in range(3)],
            "rate": rng.sample(range(2, 9), 3),
            "overhead": rand(1, 8),
        }
    if task == "bfcl-relevance":
        need = rng.choice(["read", "write"])
        other = "read" if need == "write" else "write"
        now = rand(120, 720)
        rows = []
        for scope in [need, "*", need, other, need, "*"]:
            total = rand(3, 19)
            rows.append([scope, now + rand(-6, 17), total, rand(0, total)])
        rng.shuffle(rows)
        return {"need": need, "now": now, "workspaces": rows}
    if task == "api-bank-dialogue":
        changes = []
        for version in range(1, 9):
            field = "timeout" if version % 2 else "region"
            val = (
                rng.choice(["us", "uk", "de", "jp"])
                if field == "region"
                else rng.choice(["3s", "850ms", "2s", "1500ms", "5s"])
            )
            changes.append(
                [
                    version,
                    "draft" if rand(0, 3) == 0 else "committed",
                    field,
                    None if rand(0, 4) == 0 else val,
                ]
            )
        rng.shuffle(changes)
        return {
            "defaults": {"region": rng.choice(["us", "de", "uk"]), "timeout": "2500ms"},
            "patches": changes,
        }
    if task == "when2call-clarify":
        now = rand(440, 1080)
        desks = []
        for action in [
            "call",
            "ask",
            "decline",
            "*",
            "*",
            rng.choice(["call", "ask", "decline"]),
        ]:
            start = now + rand(-120, 65)
            end = start + rand(50, 175)
            desks.append([action, start, end, rand(1, 46)])
        rng.shuffle(desks)
        return {"now": now, "desks": desks}
    raise ValueError("Unknown gateway job")


def expected(task, state, decision):
    """Derive the two operational checks from a structurally valid proposal."""
    if task == "bfcl-arguments":
        fields = [state["fields"][key] for key in decision[0][1]]
        amount = state["overhead"] + sum(cost for _, cost in fields)
        block = state["block"]
        return [
            sorted(tag for tag, _ in fields),
            ((amount + block - 1) // block) * block,
        ]
    if task == "bfcl-router":
        k = len(decision[0][1])
        prices = sorted(
            (base + k * rate, i, zone)
            for i, (zone, rate, base, latency) in enumerate(state["providers"], 1)
            if latency <= state["limit"]
        )
        return [prices[0][1], next(i for _, i, z in prices if z != prices[0][2])]
    if task == "bfcl-parallel":
        times = state["ready"].copy()
        lanes = []
        for _, args in decision:
            end, lane = min(
                (time + state["overhead"] + len(args) * state["rate"][i], i)
                for i, time in enumerate(times)
            )
            times[lane] = end
            lanes.append(lane + 1)
        return [lanes, max(times[lane - 1] for lane in lanes)]
    if task == "bfcl-relevance":
        allowed = {
            i: q - r
            for i, (role, expires, q, r) in enumerate(state["workspaces"], 1)
            if role in ("*", state["need"]) and expires > state["now"] and q > r
        }
        return [list(allowed), sum(allowed.values())]
    if task == "api-bank-dialogue":
        config = state["defaults"].copy()
        for _, status, key, value in sorted(state["patches"]):
            if status == "committed":
                config[key] = value if value is not None else state["defaults"][key]
        timeout = config["timeout"]
        ms = int(timeout[:-2]) if timeout.endswith("ms") else int(timeout[:-1]) * 1000
        return [config["region"], ms]
    if task == "when2call-clarify":
        candidates = []
        for i, (action, opening, closing, queue) in enumerate(state["desks"], 1):
            if action not in (decision, "*"):
                continue
            start = max(state["now"], opening) + queue
            if start >= closing:
                start = 1440 + opening + queue
            candidates.append((start - state["now"], i))
        wait, desk = min(candidates)
        return [desk, wait]
    raise ValueError("Unknown gateway job")
