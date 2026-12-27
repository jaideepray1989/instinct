"""Turns judge labels into scores. Everything here is arithmetic on published measurements."""
import random
from collections import defaultdict

K = 5
BOOT = 10000
HEADLINE = ("win@1", "win@5", "gain@5")


def score(answer, labels):
    """Scores for one ordered list of labels (intervention ids or NONE)."""
    by_id = {x["id"]: x for x in answer["interventions"]}
    best = max(x["effect"] for x in by_id.values() if x["effect"] is not None)
    labels = labels[:K]
    first = next((i for i, x in enumerate(labels, 1) if x in answer["winners"]), None)

    def gain(k):
        got = [by_id[x]["effect"] for x in labels[:k] if x in by_id and by_id[x]["effect"] is not None]
        return min(1.0, max([0.0] + got) / best)

    n = len(labels) or 1
    return {"win@5": float(first is not None), "win@1": float(first == 1), "mrr": 1 / first if first else 0.0,
            "gain@5": gain(K), "gain@1": gain(1),
            "duds": sum(x in by_id and by_id[x]["direction"] in ("negative", "none") for x in labels) / n,
            "untested": sum(x not in by_id for x in labels) / n, "invalid": float(not labels)}


def by_case(rows, answers):
    """model -> case -> mean score over samples."""
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        acc[r["model"]][r["case_id"]].append(score(answers[r["case_id"]], r["labels"]))
    return {m: {c: {k: sum(s[k] for s in ss) / len(ss) for k in ss[0]} for c, ss in cs.items()} for m, cs in acc.items()}


def interval(values, seed=0):
    """Mean and 95% bootstrap interval, resampling cases (one case = one source)."""
    rng, n = random.Random(seed), len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(BOOT))
    return sum(values) / n, means[int(0.025 * BOOT)], means[int(0.975 * BOOT) - 1]


def sign_flip_p(diffs, seed=0):
    """Two-sided paired permutation test on per-case differences."""
    rng, n = random.Random(seed), len(diffs)
    observed = abs(sum(diffs))
    hits = sum(abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= observed - 1e-12 for _ in range(BOOT))
    return (hits + 1) / (BOOT + 1)


def minus(x, y):
    return {k: x[k] - y[k] for k in HEADLINE}


def paired_cells(diffs):
    """Mean difference, 95% interval and p per headline metric, from one difference per case."""
    cells = []
    for k in HEADLINE:
        d = [x[k] for x in diffs]
        (mean, lo, hi), p = interval(d), sign_flip_p(d)
        cells.append(f"{100 * mean:+.0f} ({100 * lo:+.0f} to {100 * hi:+.0f}), " + (f"p={p:.2f}" if p >= 0.005 else "p<0.01"))
    return " | ".join(cells)


def report(rows, answers, cases, after=None, versus=None):
    """Markdown report: overall, per track, per quality group, and paired differences."""
    if after:
        rows = [r for r in rows if answers[r["case_id"]]["source"]["published"] > after]
    table = by_case(rows, answers)
    if not table:
        return "No scored rows."
    pct = lambda x: f"{100 * x:.0f}"
    out = []
    for name, keep in (("All cases", lambda c: True), ("Quality", lambda c: cases[c]["track"] == "quality"),
                       ("Quality: recommender, ads and search", lambda c: cases[c]["group"] == "recsys-ads-search"),
                       ("Quality: ML-bench-style tasks", lambda c: cases[c]["group"] == "ml-bench"),
                       ("Performance", lambda c: cases[c]["track"] == "performance")):
        if not any(keep(c) for m in table for c in table[m]):
            continue
        out += [f"### {name}", "", "| Model | Cases | Win@1 (95% CI) | Win@5 (95% CI) | Gain@5 (95% CI) | MRR | Duds | Untested | Invalid |",
                "|---|---|---|---|---|---|---|---|---|"]
        for m in sorted(table):
            s = [v for c, v in sorted(table[m].items()) if keep(c)]
            if not s:
                continue
            cells = [f"{pct(a)} ({pct(lo)}-{pct(hi)})" for a, lo, hi in (interval([x[k] for x in s]) for k in HEADLINE)]
            mean = lambda k: sum(x[k] for x in s) / len(s)
            out.append(f"| {m} | {len(s)} | {' | '.join(cells)} | {mean('mrr'):.2f} | {pct(mean('duds'))}% | {pct(mean('untested'))}% | {pct(mean('invalid'))}% |")
        out.append("")
    models = sorted(table)
    if len({frozenset(table[m]) for m in models}) > 1:
        out += ["Not every model was scored on every case, so compare models with the paired table below.", ""]
    pairs = [(a, b) for i, a in enumerate(models) for b in models[i + 1:]]
    head = ["| Pair | Cases | Win@1 (95% CI), p | Win@5 (95% CI), p | Gain@5 (95% CI), p |", "|---|---|---|---|---|"]
    if pairs:
        out += ["### Paired differences (points, same cases)", "", *head]
        for a, b in pairs:
            common = sorted(set(table[a]) & set(table[b]))
            if common:
                out.append(f"| {a} minus {b} | {len(common)} | {paired_cells([minus(table[a][c], table[b][c]) for c in common])} |")
        out.append("")
    if versus:
        a, b = versus
        ends = sorted({m[len(a):] for m in models if m.startswith(a)} & {m[len(b):] for m in models if m.startswith(b)})
        diffs = []
        for c in sorted(cases):
            d = [minus(table[a + e][c], table[b + e][c]) for e in ends if c in table[a + e] and c in table[b + e]]
            if d:
                diffs.append({k: sum(x[k] for x in d) / len(d) for k in HEADLINE})
        out += [f"### {a} against {b}, averaged per case over {', '.join(e.strip() or 'one run' for e in ends) or 'nothing: no names end alike'}", ""]
        out += [*head, f"| {a} minus {b} | {len(diffs)} | {paired_cells(diffs)} |", ""] if diffs else []
    return "\n".join(out)
