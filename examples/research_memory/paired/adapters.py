"""Two Instinct decision adapters and a blind, origin-free reviewer interface."""

import random
import sys

from reader import ROOT, digest, get, process, put, valid

ARMS = "ABCD"
DRAWS = "123"
EFFECTS = {"S": "synergy", "N": "antagonism", "Z": "additive"}


def menu(t, draft, alternatives):
    """Construct the same size slate with a guaranteed backup and frozen reserves."""
    plateau = len(t["history"]) > 1
    b = int(plateau)
    assert len(draft) == b + 3
    occupied = [r[0] for r in draft[: b + 1]] if plateau else []

    def ok(pair):
        return (
            len(pair) == 2
            and isinstance(pair[0], str)
            and valid(t, pair[0])
            and pair[0] not in occupied
            and isinstance(pair[1], str)
            and pair[1].strip()
        )

    slots = [("backup", draft[b])]
    for i in range(2):
        pair = alternatives[i] if i < len(alternatives) else []
        if ok(pair) and pair not in [x[1] for x in slots if x]:
            slots.append(("alternative" + str(i + 1), pair))
            if plateau:
                occupied.append(pair[0])
        else:
            slots.append(None)
    for i, x in enumerate(slots):
        if x is None:
            j, p = next(
                (j, p)
                for j, p in enumerate(draft[b + 1 :], 1)
                if ok(p) and all(y is None or y[1] != p for y in slots)
            )
            if plateau:
                occupied.append(p[0])
            slots[i] = ("reserve" + str(j), p)
    return slots


def prepare_review(j):
    process(j, "alt")
    kdraw = j[-1]
    tasks = get("public/tasks.json")
    plans = get("decisions/draft" + kdraw + ".json")
    alts = get("decisions/alt" + j + ".json")
    request = {}
    mapping = {}
    for k, t in tasks.items():
        slots = menu(t, plans[k], alts[k])
        random.Random("review-49/" + j + "/" + k).shuffle(slots)
        if k.startswith("P"):
            t["lead"] = plans[k][0]
        t["options"] = [p for _, p in slots]
        request[k] = t
        mapping[k] = [s for s, _ in slots]
    # Opaque filenames are the only review inputs a ranker receives.
    uid = digest(["anonymous", j])[:10]
    put("packets/review" + uid + ".json", request)
    put(
        "mapping/" + j + ".json",
        {"file": uid, "mapping": mapping, "binding": digest(request)},
    )
    print(uid)


def decision(j, k):
    a, d = j
    draft = get("decisions/draft" + d + ".json")[k]
    p = k.startswith("P")
    backup = draft[int(p)]
    if a == "A":
        return backup, {"origin": "backup", "filtered": [], "intervened": False}
    m = get("mapping/" + j + ".json")
    uid = m["file"]
    request = get("packets/review" + uid + ".json")
    assert m["binding"] == digest(request)
    votes = get("decisions/vote" + uid + ".json")
    assert set(votes) == set(request)
    accepted, reason = votes[k]
    assert isinstance(accepted, list) and len(set(accepted)) == len(accepted)
    assert set(accepted) <= {1, 2, 3} and reason.strip()
    # Rank only in-scope hypotheses. If none survives, keep the predeclared plan.
    idx = accepted[0] - 1 if accepted else m["mapping"][k].index("backup")
    selected = request[k]["options"][idx]
    return selected, {
        "origin": m["mapping"][k][idx],
        "filtered": [s for i, s in enumerate(m["mapping"][k], 1) if i not in accepted],
        "intervened": selected[0] != backup[0],
        "review": digest([request[k], votes[k]]),
        "abstained": not accepted,
        "reason": reason,
    }


def freeze():
    choices = {
        j: {k: decision(j, k) for k in get("public/tasks.json")}
        for j in [a + d for d in DRAWS for a in ARMS]
    }
    put("choices.json", choices)
    return choices


class Plateau:
    """One consultation changes at most edit two. Edits three and four get feedback."""

    @staticmethod
    def first(j, k):
        from base import initial

        lead = get("decisions/draft" + j[-1] + ".json")[k][0]
        return initial(k), [lead, get("choices.json")[j][k][0]]

    @staticmethod
    def feedback(t, run):
        from base import history, study

        assert len(run["trials"]) == 6
        return {
            "history": history(t, run["trials"]),
            "leader": study.best_trial(t, run["trials"])["trial"],
        }

    @staticmethod
    def last(t, request, pair):
        assert len(pair) == 2 and len({c for c, _ in pair}) == 2
        assert all(valid(request, c) and h.strip() for c, h in pair)
        return pair


class Interactions:
    """Commit the explanation, then use the unmodifiable factorial schedule."""

    @staticmethod
    def predict(j, k):
        from benchmark.autoresearch import research

        from base import initial

        run = initial(k)
        c, h = get("choices.json")[j][k][0]
        research.predict(run, EFFECTS[c], h)
        return run

    @staticmethod
    def schedule(t):
        from base import code

        return [
            (
                code(t, cfg),
                "Measure " + name + " for the prespecified factorial contrast.",
            )
            for name, cfg in zip(("B", "A", "AB"), list(t.grid())[1:], strict=True)
        ]


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze()
    else:
        (ROOT / "mapping").mkdir(exist_ok=True)
        prepare_review(sys.argv[1])
