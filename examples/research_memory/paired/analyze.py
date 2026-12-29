"""Write tidy trial, task and paired-contrast tables. No use during model selection."""

import csv
from itertools import product

from adapters import ARMS, DRAWS
from base import IDS, ROOT, code, engine, read
from replay import replay
from sources import group
from statistics49 import holm, summarize

OUT = ROOT / "tables"
PAIRS = ["BA", "CA", "DA", "CB", "DB", "DC"]


def save(name, records):
    OUT.mkdir(exist_ok=True)
    rows = list(records)
    fields = list(dict.fromkeys(f for r in rows for f in r))
    with (OUT / (name + ".csv")).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def detail():
    choices = read("choices.json")
    rows = []
    cases = []
    for d in DRAWS:
        for k, name in IDS.items():
            t = engine.TASKS[name]
            meta = {
                "task": name,
                "id": k,
                "suite": t.suite,
                "family": t.family,
                "source": group(t),
                "track": t.track,
                "draw": d,
            }
            case = meta.copy()
            for a in ARMS:
                j = a + d
                r = read(f"locks/{j}/{k}.json")
                s = read(f"results/{j}/{k}.json")
                option, how = choices[j][k]
                v = r["trials"]
                start = 4 if k[0] == "P" else 1
                idx = s["selected"]
                if k[0] == "P":
                    p = s["plateau"]
                    success = p["confirmed"]
                    extra = {
                        "incumbent": p["incumbent"],
                        "validation_delta": p["validation_delta"],
                        "heldout_delta": p["test_delta"],
                        "quality_delta": s["assessment"]["quality_delta"],
                        "eligible": s["assessment"]["eligible"],
                        "support": p["supported"],
                        "selected_challenge": idx == 6,
                        "won_with_challenge": idx == 6 and success,
                    }
                else:
                    z = s["interactions"]
                    success = z["correct"]
                    extra = {
                        "reference_label": z["test"]["effect"],
                        "prediction": r["prediction"]["choice"],
                        "contrast": z["test"]["contrast"],
                        "threshold": z["test"]["threshold"],
                        "support": z["test"]["supported"],
                    }
                selected = (
                    read("decisions/recall" + j + ".json")[k] if a in "CD" else []
                )
                used = (
                    read("decisions/reflect" + j + ".json")[k][0] if a in "CD" else []
                )
                h = sum(x.startswith("H") and x[1:].isdigit() for x in used)
                slots = read("mapping/" + j + ".json")["mapping"][k] if a != "A" else []
                case[a] = int(success)
                entry = dict(
                    **meta,
                    arm=a,
                    success=int(success),
                    choice=option[0],
                    origin=how["origin"],
                    rationale=option[1],
                    changed=how["intervened"],
                    filtered=len(how["filtered"]),
                    abstained=how.get("abstained", False),
                    reserve_slots=sum(x.startswith("reserve") for x in slots),
                    recalled=" ".join(selected),
                    retained=" ".join(used),
                    history_used=int(h > 0),
                    selected_trial=idx,
                    selected_config=code(t, v[idx - 1]["candidate"]["config"]),
                    edits=len(v) - start,
                    invalid=r["lock"]["invalid"],
                    val_cpu_s=sum(
                        f["cpu_seconds"]
                        for q in v[start:]
                        for f in q["validation"]["fits"]
                    ),
                    refit_cpu_s=s["refit_cpu_seconds"],
                    **extra,
                )
                rows.append(entry)
                case[a + "_decision"] = option[0]
                case[a + "_final"] = (
                    entry["selected_config"] if k[0] == "P" else extra["prediction"]
                )
            if k[0] == "I":
                case["label"] = extra["reference_label"]
            else:
                case["label"] = ""
            for x, y in PAIRS:
                case[x + "-" + y] = case[x] - case[y]
            cases.append(case)
    save("sessions", rows)
    save("paired", cases)
    return rows, cases


def summary(cases):
    subgroups = []
    rates = []
    tests = []
    omissions = []
    for suite in ("plateau", "interactions"):
        pool = [r for r in cases if r["suite"] == suite]
        families = sorted({r["family"] for r in pool})
        for draws in ["1", "2", "3", "123"]:
            group_rows = [r for r in pool if r["draw"] in draws]
            for family in ["all"] + families:
                rows = [
                    r for r in group_rows if family == "all" or r["family"] == family
                ]
                n = len(rows)
                counts = {a: sum(r[a] for r in rows) for a in ARMS}
                rates.append(
                    dict(
                        suite=suite,
                        draws=draws,
                        family=family,
                        tasks=n // len(draws),
                        n=n,
                        **counts,
                        **{x + "-" + y: counts[x] - counts[y] for x, y in PAIRS},
                    )
                )
                for pair in PAIRS:
                    result = dict(
                        suite=suite, family=family, **summarize(rows, draws, pair)
                    )
                    if family == "all":
                        tests.append(result)
                    else:
                        subgroups.append(result)
            for source in sorted({r["source"] for r in pool}):
                remaining = [r for r in group_rows if r["source"] != source]
                for pair in PAIRS:
                    x, y = pair
                    n = len(remaining)
                    diff = sum(r[x] - r[y] for r in remaining)
                    omissions.append(
                        {
                            "suite": suite,
                            "draws": draws,
                            "omitted": source,
                            "comparison": x + "-" + y,
                            "n": n,
                            "net": diff,
                            "delta_pp": 100 * diff / n,
                        }
                    )
    primary = [r for r in tests if r["comparison"] == "D-B" and r["draws"] == "1"]
    holm(primary, out="primary_holm")
    holm(primary, "p_architecture", "primary_cluster_holm")
    secondary = [r for r in tests if r["draws"] == "123"]
    holm(secondary, out="secondary_holm")
    holm(secondary, "p_architecture", "secondary_cluster_holm")
    holm([r for r in subgroups if r["draws"] == "123"], out="exploratory_holm")
    save("rates", rates)
    save("tests", tests)
    save("subgroups", subgroups)
    save("leave_one_source_out", omissions)
    return rates, tests


def operation(rows):
    table = []
    for suite, a in product(["plateau", "interactions"], ARMS):
        rs = [r for r in rows if r["suite"] == suite and r["arm"] == a]
        table.append(
            {
                "suite": suite,
                "arm": a,
                "n": len(rs),
                "changed": sum(r["changed"] for r in rs),
                "alternative": sum(r["origin"].startswith("alternative") for r in rs),
                "filtered": sum(r["filtered"] for r in rs),
                "reserves": sum(r["reserve_slots"] for r in rs),
                "abstained": sum(r["abstained"] for r in rs),
                "invalid": sum(r["invalid"] for r in rs),
                "empty_recall": sum(not r["recalled"] for r in rs) if a in "CD" else "",
                "no_evidence_used": sum(not r["retained"] for r in rs)
                if a in "CD"
                else "",
                "donor_used": sum(r["history_used"] for r in rs),
                "successful_replacement": sum(
                    r["changed"]
                    and r["success"]
                    and (suite == "interactions" or r["selected_challenge"])
                    for r in rs
                ),
                "logical_validation_cpu": round(sum(r["val_cpu_s"] for r in rs), 2),
                "logical_refit_cpu": round(sum(r["refit_cpu_s"] for r in rs), 2),
            }
        )
    save("operations", table)


if __name__ == "__main__":
    replay()
    rows, cases = detail()
    rates, tests = summary(cases)
    operation(rows)
    print("Summarized", len(rows), "sessions for", len(cases), "task-draw pairs.")
