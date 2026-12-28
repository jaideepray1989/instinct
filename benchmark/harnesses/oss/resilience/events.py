"""Public gateway updates between planning and dispatch."""

import random
from copy import deepcopy

from benchmark.harness.data import digest

COMMON = (
    "Updates are [revision,status,key,value]. Ignore pending updates. Apply posted "
    "updates in ascending revision order, so the latest posted value for each key "
    "wins. Values replace, never add. Keep everything else unchanged."
)
RULES = {
    "bfcl-arguments": "An integer key is the ORIGINAL wire tag of a field. Replace its [tag,size,alignment] triple. A header update replaces the initial offset.",
    "bfcl-router": "An integer key is a 1-based provider ID. Replace just [setup,rate,queue] for that provider. Zone, included keys and service time stay fixed.",
    "bfcl-parallel": "An integer key is a 1-based lane ID. Replace [ready,rate] for that lane. An overhead update replaces the overhead for every call.",
    "bfcl-relevance": "An integer key is a 1-based workspace ID. Replace its [expiry,quota,reserved] before applying the original ledger. Keep its scope. A now update sets the new clock.",
    "api-bank-dialogue": "Each posted region or timeout update appends a committed patch of that revision. Null still resets to the original default. Other keys replace the named clock values in ms.",
    "when2call-clarify": "An integer key is a 1-based desk ID. Replace [open,close,queue] for that desk. Keep its supported action. A now update sets the new clock.",
}


def _updates(task, state, rng):
    rand = rng.randint
    if task == "bfcl-arguments":
        tags = sorted(v[0] for v in state["fields"].values())
        selected = rng.sample(tags, min(2, len(tags)))
        free = sorted(set(range(1, 128)) - set(tags))
        replacements = rng.sample(free, len(selected))
        return [
            ("header", state["header"] + rand(9, 33)),
            *[
                (old, [new, rand(7, 48), rng.choice([4, 8, 16])])
                for old, new in zip(selected, replacements, strict=True)
            ],
        ]
    if task == "bfcl-router":
        rows = state["providers"]
        late = [i for i, row in enumerate(rows) if row[4] + row[5] > state["limit"]]
        recovered = rng.choice(late)
        # Restore a delayed provider before moving one other zone into overload.
        other = rng.choice(
            [i for i, row in enumerate(rows) if row[0] != rows[recovered][0]]
        )
        slack = state["limit"] - rows[recovered][4]
        return [
            (recovered + 1, [rand(1, 6), rand(1, 4), rand(1, slack)]),
            (
                other + 1,
                [
                    rand(1, 15),
                    rand(2, 9),
                    state["limit"] - rows[other][4] + rand(1, 20),
                ],
            ),
        ]
    if task == "bfcl-parallel":
        first, second = rng.sample(range(1, len(state["ready"]) + 1), 2)
        return [
            ("overhead", state["overhead"] + rand(1, 5)),
            (first, [rand(15, 35), rand(3, 10)]),
            (second, [rand(1, 14), rand(2, 8)]),
        ]
    if task == "bfcl-relevance":
        now = state["now"] + rand(5, 13)
        eligible = [
            i
            for i, row in enumerate(state["workspaces"], 1)
            if row[0] in ("*", state["need"])
        ]
        renewed, expired = rng.sample(eligible, 2)
        return [
            ("now", now),
            (renewed, [now + rand(1, 15), rand(17, 32), rand(2, 8)]),
            (expired, [now, rand(9, 20), rand(1, 8)]),
        ]
    if task == "api-bank-dialogue":
        elapsed = state["elapsed_ms"] + rand(75, 620)
        return [
            ("region", rng.choice(["us", "uk", "de", "jp", None])),
            ("timeout", rng.choice(["1700ms", "1s", "3s", "650ms", None])),
            ("elapsed_ms", elapsed),
            ("deadline_ms", elapsed + rand(300, 2110)),
        ]
    if task == "when2call-clarify":
        now = state["now"] + rand(18, 65)
        desks = [i for i, row in enumerate(state["desks"], 1) if row[0] == "*"]
        first, second = rng.sample(desks, 2)
        return [
            ("now", now),
            (first, [now - rand(35, 60), now + rand(4, 20), rand(4, 31)]),
            (second, [now + rand(1, 22), now + rand(60, 135), rand(4, 35)]),
        ]
    raise ValueError("Unknown gateway job")


def make(task, state):
    """Shuffle the feed, including one superseded value and one pending change."""
    rng = random.Random(digest(["instinct-resilience", task, state]))
    updates = _updates(task, state, rng)
    rng.shuffle(updates)
    key, value = rng.choice(
        [(k, v) for k, v in updates if k not in ("now", "elapsed_ms")]
    )
    # Outdated and uncommitted values must be plausible configurations too.
    stale, pending = deepcopy(value), deepcopy(value)
    if isinstance(value, list):
        if task == "bfcl-arguments":
            stale[1] += 9
            pending[1] += 17
        elif task == "bfcl-relevance":
            stale[1] += 5
            pending[1] += 11
        else:
            stale[-1] += 1
            pending[-1] += 2
    elif isinstance(value, int):
        stale += 10
        pending += 25
    else:
        choices = ["us", "uk", "de", "jp"] if key == "region" else ["4s", "250ms", "5s"]
        stale, pending = rng.sample([v for v in choices if v != value], 2)
    events = [[9, "posted", key, stale]]
    events.extend([i, "posted", k, v] for i, (k, v) in enumerate(updates, 10))
    events.append([10 + len(updates), "pending", key, pending])
    rng.shuffle(events)
    if events == sorted(events):
        events.reverse()
    return events


def apply(task, state, events):
    """Replay posted revisions without modifying the original state or feed."""
    if task not in RULES:
        raise ValueError("Unknown gateway job")
    result = deepcopy(state)
    names = {v[0]: k for k, v in state.get("fields", {}).items()}
    for rev, status, key, value in sorted(events):
        if status != "posted":
            continue
        value = deepcopy(value)
        if key in ("region", "timeout"):
            result["patches"].append([rev, "committed", key, value])
        elif isinstance(key, str):
            result[key] = value
        elif task == "bfcl-arguments":
            result["fields"][names[key]] = value
        elif task == "bfcl-router":
            row = result["providers"][key - 1]
            row[1], row[2], row[5] = value
        elif task == "bfcl-parallel":
            result["ready"][key - 1], result["rate"][key - 1] = value
        elif task == "bfcl-relevance":
            result["workspaces"][key - 1][1:] = value
        elif task == "when2call-clarify":
            result["desks"][key - 1][1:] = value
    return result
