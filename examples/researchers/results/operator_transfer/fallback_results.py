"""Descriptive results of frozen-response routing. No additional inference."""

from statistics import mean

from .summarize import read, require


def keyed(name):
    rows = read(name)
    table = {(r["task"], r["draw"]): r for r in rows}
    require(len(rows) == len(table) == 42)
    return table


def check_routes():
    routes, openings, pairs = map(keyed, ("routes", "fallback-check", "paired"))
    require(routes.keys() == openings.keys() == pairs.keys())
    require({draw for _, draw in routes} == set("123"))
    tasks = {t for t, _ in routes}
    require(len(tasks) == 14)
    require(all(sum(t.split(".")[1] == f for t in tasks) == 7 for f in ("gr", "dnn")))
    trials = {
        (e["task"], e["draw"], e["arm"], e["edit"]): e for e in read("experiments")
    }
    require(len(trials) == 504)
    rows = []
    for key, route in routes.items():
        t, d = key
        a = route["arm"]
        p = pairs[key]
        require(a == ("E" if int(p["E_eligible"]) else "N"))
        require(openings[key]["source"] == ("independent" if a == "N" else "unchanged"))
        edits = [trials[t, d, a, i] for i in "123456"]
        slots = [e["edit"] for e in edits if e["challenger"] == "1"]
        expired = [e["edit"] for e in edits if e["status"] == "timeout"]
        require(set(slots) <= set("46") and route["slots"].split() == slots)
        require(route["timeouts"].split() == expired and route["edit"] not in expired)
        require(
            route["edit"] == p[a + "_edit"] and len(slots) <= int(route["reviews"]) <= 2
        )
        require(int(route["edit"] in slots) == int(p[a + "_won"]))
        rows.append(
            {
                "task": t,
                "draw": d,
                "arm": a,
                "N": float(p["N"]),
                "E": float(p["E"]),
                "F": float(p[a]),
                "trained": len(slots),
                "won": int(p[a + "_won"]),
                "timeouts": len(expired),
                "confirmed": int(p[a + "_confirmed"]),
            }
        )
    return rows


def groups(rows):
    yield "All", rows
    for family in ("dnn", "gr"):
        yield family.upper(), [r for r in rows if r["task"].split(".")[1] == family]
    for d in "123":
        yield "Draw " + d, [r for r in rows if r["draw"] == d]
    for t in sorted({r["task"] for r in rows}):
        yield t, [r for r in rows if r["task"] == t]


def summary(rows):
    for name, items in groups(rows):
        tasks = sorted({r["task"] for r in items})
        n, e, f = (mean(r[k] for r in items) for k in "NEF")

        def counts(k, items=items, tasks=tasks):
            diffs = [
                mean(r["F"] - r[k] for r in items if r["task"] == t) for t in tasks
            ]
            return "/".join(
                map(
                    str,
                    (
                        sum(d > 0 for d in diffs),
                        diffs.count(0),
                        sum(d < 0 for d in diffs),
                    ),
                )
            )

        yield {
            "group": name,
            "matched_max": n,
            "original": e,
            "fallback": f,
            "vs_max": f - n,
            "vs_original": f - e,
            "wtl_max": counts("N"),
            "wtl_original": counts("E"),
        }


if __name__ == "__main__":
    import csv
    import sys

    rows = check_routes()
    results = list(summary(rows))
    writer = csv.DictWriter(
        sys.stdout, fieldnames=list(results[0]), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(results)
