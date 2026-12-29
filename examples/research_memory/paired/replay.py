"""Recompute all endpoints, verify commitments, paired refits and provenance without private packs."""

from collections import Counter
from math import isclose
from statistics import mean

from benchmark.autoresearch import research, scoring

from adapters import ARMS, DRAWS, freeze, prepare_review, process
from base import IDS, code, engine, read
from execute import audit


def replay():
    for j in [a + d for a in "BCD" for d in DRAWS]:
        process(j, "prepare")
        prepare_review(j)
    freeze()
    audit()
    panels = read("panels.json")
    assert len(set(panels)) == 3
    totals = Counter()
    cache = {}
    for d in DRAWS:
        for k, name in IDS.items():
            t = engine.TASKS[name]
            signatures = {}
            for a in ARMS:
                j = a + d
                r = read(f"locks/{j}/{k}.json")
                s = read(f"results/{j}/{k}.json")
                assert s["pack"] == panels[int(d) - 1]
                assert s["commitment"] == r["commitment"] and s["task"] == name
                assert (
                    s["selected"]
                    == r["lock"]["selected"]
                    == r["lock"]["validation_best"]
                )
                assert len(s["baseline"]) == len(s["final"]) == 3
                for trial in r["trials"]:
                    c = code(t, trial["candidate"]["config"])
                    v = trial["validation"]
                    scores = tuple(x["score"] for x in v["fits"])
                    assert len(scores) == 2 and isclose(mean(scores), v["score"])
                    assert cache.setdefault((k, c), scores) == scores

                def agree(key, val, signatures=signatures):
                    assert signatures.setdefault(key, val) == val

                agree("baseline", s["baseline"])
                if k[0] == "I":
                    values = s["interactions"]["scores"]
                    agree("factorial", values)
                    assert (
                        research.interaction_result(t, r, values) == s["interactions"]
                    )
                    assert values["base"] == s["baseline"]
                    assert values[research.ARMS[s["selected"] - 1]] == s["final"]
                    result = s["interactions"]["correct"]
                else:
                    p = s["plateau"]
                    agree("incumbent", p["incumbent_scores"])
                    again = scoring.assess(
                        t,
                        r,
                        s,
                        p["incumbent"],
                        p["incumbent_scores"],
                        p["incumbent_size"],
                    )
                    assert again == s["assessment"]
                    assert again["confirmed"] == p["confirmed"]
                    assert again["delta"] == p["test_delta"]
                    result = p["confirmed"]
                agree(
                    (
                        "choice",
                        code(t, r["trials"][s["selected"] - 1]["candidate"]["config"]),
                    ),
                    s["final"],
                )
                totals[(k[0], a)] += int(result)
    print("Replayed 588 paired endpoints from locked trials and released measurements.")
    return totals


if __name__ == "__main__":
    replay()
