"""Reconstruct all delayed choices and score both panel sets from public observations."""

import csv
from math import isclose
from statistics import mean

from benchmark.autoresearch import plateau, scoring

from base import IDS, ROOT, code, engine, read, study
from sources import group
from statistics49 import holm, summarize
from timing import DIR, DRAWS, KEYS, packet, prepare
from timing_run import ARMS, ROUNDS, delayed, freeze


def save(name, rows):
    path = ROOT / DIR / (name + ".csv")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def assess(t, r, values):
    """Reapply both eligibility gates and the official incumbent-relative assessment."""
    prefix = plateau.check_prefix(r)
    i = prefix["lock"]["selected"]
    selected = r["lock"]["selected"]

    def measured(n):
        row = r["trials"][n - 1]
        v = row["validation"]
        seq = values[code(t, row["candidate"]["config"])]
        assert len(seq) == 3
        assert isclose(mean(z["score"] for z in v["fits"]), v["score"])
        return seq, v["parameters"] + v["buffers"]

    base, b_size = measured(1)
    old, o_size = measured(i)
    final, f_size = measured(selected)
    result = {
        "baseline": base,
        "baseline_size": b_size,
        "final": final,
        "final_size": f_size,
    }
    return scoring.assess(t, r, result, i, old, o_size)


def reconstruct():
    prepare()
    receipt = read(DIR / "locks.json")
    refits = read(DIR / "refits.json")
    packs = read(DIR / "packs.json")
    assert receipt["panels"] == packs and packs["original"] == read("panels.json")
    assert len(set(packs["original"] + packs["fresh"])) == 6
    frozen = freeze()
    assert frozen["binding"] == receipt["binding"]
    changes = receipt["changed_validation"]
    rows = []
    options = []
    for d in DRAWS:
        tasks, mapping = packet(d)
        votes = read(DIR / f"votes/{d}.json")
        for k in KEYS:
            t = engine.TASKS[IDS[k]]
            entry = frozen["choices"][d][k]
            challenger = entry[1] != "backup"
            assert (d + k in changes) == challenger
            runs = {a: read(f"locks/{a}{d}/{k}.json") for a in "AD"}
            runs["L"] = delayed(k, d, entry, changes.get(d + k))
            for a, r in runs.items():
                assert study.check_lock(r).id == IDS[k]
                assert r["commitment"] == receipt["commitments"][a + d + k]
                assert len(r["trials"]) == 8 and not r["lock"]["invalid"]
                assert r["lock"]["selected"] == r["lock"]["validation_best"]
            assert runs["A"]["trials"][:7] == runs["L"]["trials"][:7]

            def cfg(a, n, runs=runs, t=t):
                return code(t, runs[a]["trials"][n - 1]["candidate"]["config"])

            assert cfg("A", 7) == tasks[k]["lead"][0]
            assert cfg("A", 8) == tasks[k]["options"][mapping[k].index("backup")][0]
            assert (cfg("L", 8) != cfg("A", 8)) == challenger
            base = {
                "task": t.id,
                "draw": int(d),
                "id": k,
                "family": t.family,
                "track": t.track,
                "source": group(t),
            }
            for idx, (c, h) in enumerate(tasks[k]["options"], 1):
                order, reason = votes[k]
                options.append(
                    dict(
                        **base,
                        option=idx,
                        origin=mapping[k][idx - 1],
                        code=c,
                        rank=order.index(idx) + 1 if idx in order else "",
                        chosen=c == entry[0][0],
                        hypothesis=h,
                        review=reason,
                    )
                )
            for panel in ROUNDS:
                ref = refits[panel + d + k]
                row = dict(
                    panel=panel,
                    **base,
                    incumbent=tasks[k]["history"][
                        read("public/tasks.json")[k]["leader"] - 1
                    ][0],
                    challengers=len(mapping[k]) - 1,
                    replaced=int(challenger),
                    fixed_third=cfg("A", 7),
                    plain_fourth=cfg("A", 8),
                    late_fourth=cfg("L", 8),
                    current_second=cfg("D", 6),
                    plain_second=cfg("A", 6),
                )
                for a, r in runs.items():
                    score = assess(t, r, ref["scores"])
                    idx = r["lock"]["selected"]
                    assert score["confirmed"] == ref["success"][a]
                    if panel == "original" and a in "AD":
                        original = read(f"results/{a}{d}/{k}.json")
                        assert score == original["assessment"]
                        assert original["pack"] == packs["original"][int(d) - 1]
                    row[a] = int(score["confirmed"])
                    row[a + "_trial"] = idx
                    row[a + "_model"] = cfg(a, idx)
                    row[a + "_val_gain"] = score["validation_delta"]
                    row[a + "_test_gain"] = score["delta"]
                    row[a + "_test_quality_gain"] = score["quality_delta"]
                    row[a + "_eligible"] = int(score["eligible"])
                    row[a + "_supported"] = int(score["supported"])
                row["L-A"] = row["L"] - row["A"]
                row["L-D"] = row["L"] - row["D"]
                rows.append(row)
    assert len({(r["panel"], r["task"], r["draw"]) for r in rows}) == len(rows) == 126
    assert len(receipt["commitments"]) == 189
    save("paired", rows)
    save("review", options)
    return rows


def summarize_all(rows):
    rates = []
    tests = []
    for panel in ROUNDS:
        group_rows = [r for r in rows if r["panel"] == panel]
        for draws in ["1", "2", "3", DRAWS]:
            for family in ["all"] + sorted({r["family"] for r in group_rows}):
                subset = [
                    r
                    for r in group_rows
                    if str(r["draw"]) in draws and family in ("all", r["family"])
                ]
                assert len(subset) == len({r["task"] for r in subset}) * len(draws)
                y = {a: sum(r[a] for r in subset) for a in ARMS}
                rates.append(
                    dict(
                        panel=panel,
                        draws=draws,
                        family=family,
                        n=len(subset),
                        **y,
                        L_minus_A=y["L"] - y["A"],
                        L_minus_D=y["L"] - y["D"],
                        replaced=sum(r["replaced"] for r in subset),
                        memory_selected=sum(
                            r["replaced"] and r["L_trial"] == 8 for r in subset
                        ),
                        memory_confirmed=sum(
                            r["replaced"] and r["L_trial"] == 8 and r["L"]
                            for r in subset
                        ),
                        changed_final=sum(r["A_model"] != r["L_model"] for r in subset),
                    )
                )
                for pair in ("LD", "LA"):
                    tests.append(
                        dict(
                            panel=panel,
                            family=family,
                            **summarize(subset, draws, pair),
                            holm=None,
                        )
                    )
        holm(
            [
                r
                for r in tests
                if r["draws"] == DRAWS and r["family"] == "all" and r["panel"] == panel
            ],
            out="holm",
        )
    save("rates", rates)
    save("tests", tests)
    for r in rates:
        if r["family"] == "all" and r["draws"] == DRAWS:
            print(r)
    for r in tests:
        if r["holm"] is not None:
            print(r)


if __name__ == "__main__":
    summarize_all(reconstruct())
