"""Read-only participant adapter. The model commits a batch before each next view."""

import hashlib
import json
import sys
from pathlib import Path

from core.memory.knowledge import Knowledge
from core.memory.research import ResearchMemory

ROOT = Path(__file__).resolve().parent


def get(p):
    return json.loads((ROOT / p).read_text())


def put(p, x):
    f = ROOT / p
    if f.exists():
        if digest(get(p)) != digest(x):
            raise ValueError("already committed " + str(p))
        return
    f.write_text(json.dumps(x, ensure_ascii=False))


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def valid(t, c):
    if len(t["history"]) == 1:
        return c in ["S", "N", "Z"]
    return (
        len(c) == len(t["axes"])
        and all(n in "123456789" and int(n) <= len(a[1]) for n, a in zip(c, t["axes"]))
        and c not in [h[0] for h in t["history"]]
    )


def process(j, stage):
    a, d = j
    folder = ROOT / "kb" / ("combined" if a == "D" else "papers")
    out = "packets/" + j + ".json"
    tasks = get("public/tasks.json")
    if stage == "prepare":
        plans = get("decisions/draft" + d + ".json")
        assert set(plans) == set(tasks)
        for k, t in tasks.items():
            assert len(plans[k]) == (4 if k[0] == "P" else 3) and all(
                valid(t, c) and h.strip() for c, h in plans[k]
            ), k
            if k[0] == "P":
                assert len({c for c, h in plans[k]}) == 4, k
            t["plans"] = plans[k][:2]
        return put(
            out,
            {
                "catalog": Knowledge.load(folder).catalog()
                if a != "B"
                else "Independent critique of registered axes",
                "tasks": tasks,
            },
        )
    packet = get(out)

    def load(s):
        v = get("decisions/" + s + j + ".json")
        assert set(v) == set(tasks), set(v) ^ set(tasks)
        return v

    selected = load("recall")
    scoped = {}
    answers = load("reflect") if stage != "recall" else {}

    def callback(p):
        if "questions" in p:
            return {"q": selected[k]}
        scoped[k] = p["cases"]["q"]["evidence"]
        u, h, f = answers[k]
        return {"q": {"use": u, "answer": h, "check": f}}

    if a != "B":
        mem = ResearchMemory(folder, callback)
    for k, t in packet["tasks"].items():
        ids = selected[k]
        assert isinstance(ids, list) and len(ids) == len(set(ids)) <= 2, k
        if a == "B":
            scoped[k] = {x: dict(t["axes"])[x] for x in ids}
        else:
            question = (
                "Evaluate both plans and identify a relevant mechanism, limitation and test. "
                + json.dumps(t, ensure_ascii=False)
            )
            try:
                token = mem.recall(question)
                if answers:
                    mem.reflect(token)
                else:
                    scoped[k] = {
                        key: {
                            field: v
                            for field, v in record.items()
                            if field not in ("source", "pairs")
                        }
                        for key, record in token.evidence.items()
                    }
            except Exception as e:
                raise ValueError(k, ids, str(e)) from e
        if answers:
            use, h, f = answers[k]
            assert set(use) <= set(ids) and h.strip() and f.strip(), k
    put("packets/scoped" + j + ".json", scoped)
    put("packets/recall" + j + ".json", digest([packet, selected, scoped]))
    if answers:
        put(
            "packets/reflect" + j + ".json", digest([packet, selected, scoped, answers])
        )
    if stage == "alt":
        alts = load("alt")
        for k, pairs in alts.items():
            assert len(pairs) == 2 and all(
                isinstance(c, str) and h.strip() for c, h in pairs
            ), k
            t = packet["tasks"][k]
            if not all(valid(t, c) for c, h in pairs) or (
                k[0] == "P" and len({c for c, h in t["plans"] + pairs}) != 4
            ):
                print("will fall back for invalid or duplicate slot", k)
        put(
            "packets/alt" + j + ".json",
            digest([packet, selected, scoped, answers, alts]),
        )


if __name__ == "__main__":
    process(*sys.argv[1:])
