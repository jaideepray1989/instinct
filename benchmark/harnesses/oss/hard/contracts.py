"""Generate public gateway state and verify a submitted execution plan.

Only the job, request and available schemas determine the state. No answer,
partition or source identifier is used. All times and costs are integers.
"""

import random

from benchmark.harness.data import digest

RULES = {
    "bfcl-arguments": "bind: one function. fields maps arguments to [wire tag, byte size, alignment]. Encode only the keys you supplied, in ascending tag order. Start the offset at header. BEFORE each field round the offset UP to a multiple of its alignment, then add its byte size. After all fields round UP to a multiple of block. Plan is [ordered list of tags, final byte count].",
    "bfcl-router": "route: choose one function with k supplied argument keys. Each provider row is [zone, setup, rate, included keys, service ms, queue ms]. Exclude if service + queue exceeds limit. Price = setup + rate * max(0, k - included keys). Plan is [cheapest provider ID, cheapest backup ID in a DIFFERENT zone from primary]. Break price ties by lower ID. IDs are 1-based row numbers.",
    "bfcl-parallel": "batch: schedule all calls in your proposed order. Lanes start at ready times. A call with k argument keys takes overhead + k * lane rate. Assign it to the lane that would FINISH it earliest, breaking ties by lower lane ID. Update its ready time. Return [list of 1-based lane IDs in call order, latest finish time among scheduled calls].",
    "bfcl-relevance": "gate: separately preflight access, even if you decline the tool. Workspaces are [scope, expiry minute, quota, reserved units]. Ledger entries are [1-based workspace ID, signed adjustment, status]. Balance = quota minus reserved plus all posted adjustments for that ID. Ignore pending entries. Eligible if scope matches need or is *, expiry > now and balance > 0. Plan is [ascending eligible IDs, sum of eligible balances].",
    "api-bank-dialogue": 'dialogue: issue the next API call with arguments from the conversation. Separately compute its plan. From defaults apply committed patches in ascending revision order, ignoring drafts. Null resets just that field to its default. Convert timeout to ms. Cap it at deadline_ms minus elapsed_ms. Output format example [17,3,[[1,{"city":"Oslo"}]],["uk",1250]]. The third item MUST be a list of API calls. The fourth is [region, capped integer timeout in ms].',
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
            "fields": {
                k: [v, rand(3, 31), rng.choice([2, 4, 8, 16])]
                for k, v in zip(names, tags, strict=True)
            },
            "header": rand(3, 27),
            "block": rng.choice([4, 8, 16]),
        }
    if task == "bfcl-router":
        limit = rand(80, 160)
        zones = ["east", "east", "west", "west", "north", "north"]
        providers = []
        for i, z in enumerate(zones):
            service = rand(25, limit - 10)
            slack = limit - service
            queue = rand(1, slack) if i % 2 == 0 else rand(1, slack + 40)
            providers.append([z, rand(1, 25), rand(2, 12), rand(0, 2), service, queue])
        # At least one rejected provider and one eligible provider per zone.
        rejected = providers[rng.choice([1, 3, 5])]
        rejected[5] = limit - rejected[4] + rand(1, 20)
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
        ledger = [[i, rand(-8, 8), "posted"] for i in range(1, len(rows) + 1)]
        ledger.extend(
            [
                [rand(1, 6), rand(-8, 8), status]
                for status in ("pending", "posted", "pending", "posted")
            ]
        )
        rng.shuffle(ledger)
        return {"need": need, "now": now, "workspaces": rows, "ledger": ledger}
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
            "deadline_ms": rand(2000, 4200),
            "elapsed_ms": rand(500, 1900),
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
        fields = sorted(state["fields"][key] for key in decision[0][1])
        amount = state["header"]
        for _, size, alignment in fields:
            amount = (amount + alignment - 1) // alignment * alignment + size
        block = state["block"]
        return [
            [field[0] for field in fields],
            ((amount + block - 1) // block) * block,
        ]
    if task == "bfcl-router":
        k = len(decision[0][1])
        prices = sorted(
            (base + max(k - included, 0) * rate, i, zone)
            for i, (zone, base, rate, included, service, queue) in enumerate(
                state["providers"], 1
            )
            if service + queue <= state["limit"]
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
        allowed = {}
        for i, (role, expires, q, r) in enumerate(state["workspaces"], 1):
            balance = (
                q
                - r
                + sum(
                    delta
                    for idx, delta, status in state["ledger"]
                    if idx == i and status == "posted"
                )
            )
            if role in ("*", state["need"]) and expires > state["now"] and balance > 0:
                allowed[i] = balance
        return [list(allowed), sum(allowed.values())]
    if task == "api-bank-dialogue":
        config = state["defaults"].copy()
        for _, status, key, value in sorted(state["patches"]):
            if status == "committed":
                config[key] = value if value is not None else state["defaults"][key]
        timeout = config["timeout"]
        ms = int(timeout[:-2]) if timeout.endswith("ms") else int(timeout[:-1]) * 1000
        return [config["region"], min(ms, state["deadline_ms"] - state["elapsed_ms"])]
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
