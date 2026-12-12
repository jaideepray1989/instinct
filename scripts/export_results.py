"""Recompute the compact CSV audit trail. Run from the project root."""
import csv
from pathlib import Path

from modelgrove.impact import aggregate, evaluate, paired


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def context_rows(path):
    with path.open(encoding="utf-8") as fp:
        return [dict(id=r["issue"], corpus=r["corpus"], required=r["required"].split(),
                     ranked={k: r[k].split() for k in ("code", "flat", "hybrid", "combined")})
                for r in csv.DictReader(fp)]


def export(root):
    report = evaluate()
    extra = context_rows(root / "issue-context.csv")
    report["summary"]["issue_context"] = aggregate(extra)
    for mode in ("hybrid", "combined"):
        report["comparisons"]["issue_context_" + mode] = paired(extra, "code", mode)
    metrics = []
    for group, methods in report["summary"].items():
        for method, s in methods.items():
            metrics.append(dict(group=group, method=method, n=s["n"], complete=s["complete"],
                                complete_rate=round(s["complete"] / s["n"], 6),
                                recall3=round(s["recall"], 6), hit1=round(s["top1"] / s["n"], 6),
                                mrr3=round(s["mrr3"], 6)))
    write(root / "metrics.csv", metrics)
    pairs = []
    for group, row in report["comparisons"].items():
        pairs.append(dict(group=group, reference=row["reference"], candidate=row["candidate"],
                          n=row["n"], net_pp=round(row["delta_pp"], 5), exact_p=round(row["exact_p"], 8),
                          won=len(row["wins"]), lost=len(row["losses"]),
                          wins=" ".join(row["wins"]), losses=" ".join(row["losses"])))
    write(root / "paired.csv", pairs)
    methods = dict.fromkeys([*report["queries"][0]["ranked"], "pool3"], "")
    rankings = []
    for row in report["queries"]:
        rankings.append(dict(corpus=row["corpus"], id=row["id"], kind=row["kind"],
                             required=" ".join(row["required"]), **(methods | {
                                 m: " ".join(keys) for m, keys in row["ranked"].items()
                             })))
    write(root / "rankings.csv", rankings)


if __name__ == "__main__":
    export(Path("results"))
