"""Decision boundary for delayed combined-memory ranking on Instinct Plateau."""

import random
from pathlib import Path

from reader import digest, get, put, valid

DIR = Path("delayed")
DRAWS = "123"
KEYS = tuple(sorted(k for k in get("public/tasks.json") if k.startswith("P")))


def candidates(task, pair, alternatives, seed):
    lead, backup = pair
    assert lead[0] != backup[0] and all(valid(task, c) for c, _ in pair)
    held = {lead[0], backup[0]}
    choices = [("backup", backup)]
    for i, option in enumerate(alternatives, 1):
        code, reason = option
        if code not in held and valid(task, code) and reason.strip():
            choices.append((f"alternative{i}", option))
            held.add(code)
    random.Random(seed).shuffle(choices)
    return choices


def packet(draw):
    """Use only the two measured rescues and the two unmeasured drafts."""
    public = get("packets/last" + draw + ".json")
    ids = get("mapping/last" + draw + ".json")
    pair = get("decisions/last" + draw + ".json")
    drafts = get("decisions/draft" + draw + ".json")
    alts = get("decisions/altD" + draw + ".json")
    tasks = {}
    mapping = {}
    for k in KEYS:
        u = ids["A" + draw + k]
        t = public[u]
        assert len(t["history"]) == 6
        assert [v[0] for v in t["history"][4:]] == [p[0] for p in drafts[k][:2]]
        slate = candidates(t, pair[u], alts[k], f"late-plateau/{draw}/{k}")
        tasks[k] = dict(t, lead=pair[u][0], options=[o for _, o in slate])
        mapping[k] = [src for src, _ in slate]
    return tasks, mapping


def prepare():
    from benchmark.autoresearch import plateau

    from adapters import Plateau
    from base import IDS, code, engine, study
    from reader import process

    assert len(KEYS) == 21
    (Path(__file__).parent / DIR / "packets").mkdir(exist_ok=True)
    bindings = {}
    committed = get("commitments.json")
    for d in DRAWS:
        process("D" + d, "prepare")
        process("D" + d, "alt")
        tasks, mapping = packet(d)
        for k, t in tasks.items():
            task = engine.TASKS[IDS[k]]
            for a in "AD":
                r = get(f"locks/{a}{d}/{k}.json")
                assert study.check_lock(r).id == task.id
                assert r["commitment"] == committed[a + d + k]
                plateau.check_prefix(r)
            f = get(f"first/A{d}/{k}.json")
            assert Plateau.feedback(task, f) == {v: t[v] for v in ["history", "leader"]}
            a = get(f"locks/A{d}/{k}.json")
            assert a["trials"][:6] == f["trials"]
            plans = get("decisions/last" + d + ".json")[
                get("mapping/last" + d + ".json")["A" + d + k]
            ]
            assert plans == [
                [code(task, row["candidate"]["config"]), row["hypothesis"]]
                for row in a["trials"][6:]
            ]
            assert (
                t["lead"] == plans[0]
                and t["options"][mapping[k].index("backup")] == plans[1]
            )
        put(DIR / f"packets/{d}.json", tasks)
        bindings[d] = digest([tasks, mapping])
    put(DIR / "bindings.json", bindings)
    print("Verified 126 control locks and 63 blind decision packets.")


def select(options, origins, reply):
    order, reason = reply
    assert isinstance(reason, str) and reason.strip()
    assert isinstance(order, list) and all(
        type(i) is int and 1 <= i <= len(options) for i in order
    )
    assert len(order) == len(set(order))
    idx = order[0] - 1 if order else origins.index("backup")
    return [options[idx], origins[idx]]


def decisions(d):
    tasks, mapping = packet(d)
    assert get(DIR / "bindings.json")[d] == digest([tasks, mapping])
    votes = get(DIR / f"votes/{d}.json")
    assert votes.keys() == tasks.keys()
    return {k: select(t["options"], mapping[k], votes[k]) for k, t in tasks.items()}


if __name__ == "__main__":
    prepare()
