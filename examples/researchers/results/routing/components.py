"""Measure whether the joint model clears both separately trained components.

This is a descriptive audit. Neither candidate outcomes nor post-fit diagnostics
are available to the live gate or its reviewer.
"""

from math import isfinite
from statistics import mean

from ..authored_ranked.verify import check, table
from .verify import EPS, MENUS, ROOT


def audit(root=ROOT):
    paths = table("outcomes", "task draw arm mode", root)
    gates = table("gates", "task draw arm mode seed", root)
    components = table("options", "task draw arm form", MENUS)
    groups = {}
    handled = set()
    for key, row in paths.items():
        t, d, a, m = key
        if row["component"] == "backup" or row["error"]:
            continue
        acc = groups.setdefault((a, m), [])
        partners = [components[t, d, a, k] for k in ("backup", row["component"])]
        best = max(float(k["retained"]) for k in partners)
        retained = mean(float(row["retained_" + i]) for i in "12")
        both = all(
            float(row["seed_" + i]) > max(float(k["seed_" + i]) for k in partners) + EPS
            for i in "12"
        )
        details = []
        for seed in ("209", "331"):
            full = (*key, seed)
            handled.add(full)
            g = gates[full]
            check(g["family"] == row["family"], "Gate family mismatch")
            lo, mu, hi, sigma, disagree = (
                float(g[k]) for k in ("minimum", "mean", "maximum", "sd", "disagree")
            )
            check(
                0 <= lo <= hi <= 1
                and lo - 1e-6 <= mu <= hi + 1e-6
                and 0 <= sigma <= (hi - lo) / 2 + 1e-6,
                "Invalid weight summary",
            )
            check(
                0 <= disagree <= 1 and (disagree * 256).is_integer(),
                "Invalid expert disagreement",
            )
            if m == "fixed":
                check(
                    lo == hi == mu == 0.5
                    and sigma == 0
                    and g["initial_gate_gradient"] == "",
                    "Changed fixed gate",
                )
            else:
                grad = float(g["initial_gate_gradient"])
                check(isfinite(grad) and grad >= 0, "Invalid initial gradient")
            details.append(g)
        check(
            details[0]["initial_gate_gradient"] == details[1]["initial_gate_gradient"],
            "Mismatched initialization",
        )
        acc.append((retained - best, both and row["edit"] == "6", details))
    check(handled == set(gates), "Unexpected gate records")
    result = {}
    for k, group in groups.items():
        stats = [g for _, _, seeds in group for g in seeds]
        zero = [
            g
            for g in stats
            if g["initial_gate_gradient"] and float(g["initial_gate_gradient"]) == 0
        ]
        result[k] = {
            "combined": len(group),
            "above_both": sum(delta > EPS for delta, _, _ in group),
            "below_best": sum(delta < -EPS for delta, _, _ in group),
            "both_seeds_and_selected": sum(both for _, both, _ in group),
            "mean_partner_weight": mean(float(g["mean"]) for g in stats),
            "initially_zero": len(zero),
            "later_variable": sum(float(g["sd"]) > 1e-6 for g in zero),
        }
    return result


if __name__ == "__main__":
    for (arm, mode), record in sorted(audit().items()):
        print(arm, mode, record)
