"""Compact audit log. Reconstruct all trials from decisions and public observations."""

import json
import sys
from unittest.mock import patch

import execute
from adapters import DRAWS, prepare_review, process
from base import IDS, ROOT, code, engine, read, study, write
from check_choices import check


def dump(name, rows):
    path = ROOT / "recordings" / name
    path.parent.mkdir(exist_ok=True)
    text = "".join(
        json.dumps(r, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n"
        for r in rows
    )
    if path.exists():
        assert path.read_text() == text
    else:
        path.write_text(text)


def rows(name):
    with (ROOT / "recordings" / name).open() as f:
        for line in f:
            yield json.loads(line)


def export():
    vals = {}
    refits = {}
    for k, t in IDS.items():
        for j in execute.JOBS:
            r = read(f"locks/{j}/{k}.json")
            for v in r["trials"][4 if k.startswith("P") else 1 :]:
                c = code(engine.TASKS[t], v["candidate"]["config"])
                x = v["validation"]
                assert vals.setdefault((k, c), x) == x
            s = read(f"results/{j}/{k}.json")
            assert r["commitment"] == s.pop("commitment")
            key = study.digest(s)
            refits.setdefault(key, {"jobs": [], "id": k, "measurement": s})[
                "jobs"
            ].append(j)
    dump(
        "validation.jsonl",
        ({"id": k, "config": c, "validation": x} for (k, c), x in sorted(vals.items())),
    )
    dump("refits.jsonl", refits.values())
    print(len(vals), "validation records and", len(refits), "distinct refit reports.")


def restore():
    """Offline only. An unknown configuration must fail rather than train."""
    for sub in ["packets", "mapping"]:
        (ROOT / sub).mkdir(exist_ok=True)
    for a in "BCD":
        for d in DRAWS:
            process(a + d, "prepare")
            prepare_review(a + d)
            check(read("mapping/" + a + d + ".json")["file"])
    bound = read("commitments.json")
    val = {
        (IDS[x["id"]], x["config"]): x["validation"] for x in rows("validation.jsonl")
    }

    def recorded(scope, t, candidate, seeds, evaluation):
        assert scope == "val"
        data = val[(t.id, code(t, candidate["config"]))]
        assert list(seeds) == [r["seed"] for r in data["fits"]]
        return data

    with patch.object(execute, "cache", recorded):
        execute.start()
        for k in execute.P:
            execute.first(k)
        execute.feedback()
        for d in DRAWS:
            check(d)
        for k in execute.I:
            execute.factorial(k)
        for k in execute.P:
            execute.last(k)
    execute.audit()
    count = 0
    for row in rows("refits.jsonl"):
        k = row["id"]
        for j in row["jobs"]:
            s = {**row["measurement"], "commitment": bound[j + k]}
            write(f"results/{j}/{k}.json", s)
            count += 1
    assert count == 588
    print("Restored", count, "sessions without fitting any model.")


if __name__ == "__main__":
    {"export": export, "restore": restore}[sys.argv[1]]()
