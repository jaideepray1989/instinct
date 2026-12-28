"""Evidence summaries compare like with like. Missing measurements stay missing."""
from collections import Counter, defaultdict
from statistics import mean, stdev

from ..search import BM25
from .records import COSTS, encode, number, permalink
from .store import outcome


def identity(t):
    if t is None:
        return None
    code = [span for span in t.sources if span["kind"] == "implementation"]
    return [t.study, t.dataset, t.split_id, t.model, t.metric, t.direction, t.ordered, t.step,
            t.conditions, sorted(t.exposure), t.hypothesis, t.config, code,
            sorted(t.patterns), sorted(t.playbooks)]


def groups(memory, **filters):
    """Match a requested outcome anywhere in a group. Preserve contrary evidence."""
    requested = {k: filters.pop(k, None) for k in ("status", "outcome")}
    rows = defaultdict(list)
    references = {}
    for t in memory.records(**filters):
        if t.baseline and t.baseline not in references:
            references[t.baseline] = memory.get(t.baseline)
        base = references.get(t.baseline)
        key = encode([identity(t), identity(base)])
        rows[key].append((t, base))
    for pairs in rows.values():
        if any((not requested["status"] or t.status == requested["status"]) and
               (not requested["outcome"] or outcome(t, b) == requested["outcome"]) for t, b in pairs):
            yield pairs


def costs(rows):
    result = {}
    for unit in COSTS:
        observed = [t.cost[unit] for t in rows if unit in t.cost]
        if observed:
            result[unit] = dict(observed=len(observed), total=sum(observed), mean=mean(observed))
    return result


def describe(pairs):
    t, base = pairs[0]
    rows = [r for r, _ in pairs]
    completed = [(r, b) for r, b in pairs if r.status == "completed"]
    gains = [(r.score - b.score) * (1 if t.direction == "max" else -1)
             for r, b in completed if b]
    unique_seeds = len({r.seed for r, _ in completed})
    observations = [dict(id=r.id, seed=r.seed, score=r.score, status=r.status, reason=r.reason,
                         baseline=r.baseline, reference_score=b.score if b else None,
                         outcome=outcome(r, b), cost=r.cost,
                         measurements=[permalink(s) for s in r.sources if s["kind"] == "measurement"])
                    for r, b in pairs]
    return dict(study=t.study, dataset=t.dataset, split_id=t.split_id, model=t.model,
                metric=t.metric, direction=t.direction, hypothesis=t.hypothesis, config=t.config,
                conditions=t.conditions, exposure=t.exposure, patterns=t.patterns, playbooks=t.playbooks,
                reference=dict(hypothesis=base.hypothesis, config=base.config) if base else None,
                trials=len(rows), completed=len(completed), distinct_completed_seeds=unique_seeds,
                outcomes=dict(Counter(item["outcome"] for item in observations)),
                mean_score=mean(r.score for r, _ in completed) if completed else None,
                mean_reference=mean(b.score for _, b in completed) if gains else None,
                mean_gain=mean(gains) if gains else None,
                gain_sd=stdev(gains) if len(gains) == unique_seeds > 1 else None,
                cost=costs(rows), observations=observations,
                implementation=[permalink(s) for s in t.sources if s["kind"] == "implementation"])


def search(memory, query="", k=3, *, related=(), **filters):
    if type(k) is not int or k <= 0:
        raise ValueError("k must be positive")
    items = {}
    docs = {}
    for pairs in groups(memory, **filters):
        t = pairs[0][0]
        items[t.id] = pairs
        docs[t.id] = " ".join([t.hypothesis, t.dataset, t.model, t.metric, t.study,
                               *t.patterns, *t.playbooks, encode(t.config),
                               *sorted({r.reason or r.status for r, _ in pairs}),
                               *sorted({outcome(r, b) for r, b in pairs})])
    if not items:
        return []
    ranks = BM25(docs).score(query) if query.strip() else dict.fromkeys(items, 1.)
    for key, pairs in items.items():
        if set(related).intersection(pairs[0][0].playbooks):
            ranks[key] += .15
    # Rank by relevance, then replication. Never promote a result just for winning.
    keys = sorted(items, key=lambda i: (-ranks[i], -len({r.seed for r, _ in items[i]}), i))
    return [dict(relevance=round(ranks[key], 6), **describe(items[key]))
            for key in keys[:k] if ranks[key] > 0]


def trajectory(rows, target=None):
    if not rows:
        raise ValueError("No such run at this snapshot")
    if not rows[0].ordered:
        raise ValueError("This study has no search order. Inspect trial curves instead.")
    if target is not None and not number(target):
        raise ValueError("Target must be finite")
    sign = 1 if rows[0].direction == "max" else -1
    totals = dict.fromkeys(COSTS, 0.)
    points = []
    best = winner = reached = None
    for t in rows:
        totals = {unit: value + t.cost[unit] for unit, value in totals.items() if unit in t.cost}
        if t.score is not None and (best is None or sign * (t.score-best) > 0):
            best, winner = t.score, t.id
        if reached is None and target is not None and best is not None and sign * (best-target) >= 0:
            reached = dict(step=t.step, cost=totals)
        points.append(dict(id=t.id, step=t.step, status=t.status, reason=t.reason, score=t.score,
                           best=best, incumbent=winner, cumulative_cost=totals))
    complete = all(p["best"] is not None for p in points)
    return dict(run=rows[0].run, metric=rows[0].metric, direction=rows[0].direction, best=best,
                winner=winner, target=target, first_reached=reached, cost=totals,
                aubc=mean(p["best"] for p in points) if complete else None, points=points)


def stats(memory, **filters):
    if filters.get("as_of") is None:
        filters["as_of"] = memory.snapshot()
    rows = list(memory.records(**filters))
    counts = Counter()
    for t in rows:
        counts[outcome(t, memory.get(t.baseline) if t.baseline else None)] += 1
    return dict(snapshot=filters["as_of"], trials=len(rows), runs=len({t.run for t in rows}),
                ordered_runs=len({t.run for t in rows if t.ordered}), outcomes=dict(counts),
                status=dict(Counter(t.status for t in rows)), studies=dict(Counter(t.study for t in rows)),
                datasets=dict(Counter(t.dataset for t in rows)), models=dict(Counter(t.model for t in rows)),
                cost=costs(rows), cited=sum(bool(t.sources) for t in rows))


def compare(memory, **filters):
    """Compact, unpooled results with trial IDs for drilling into each contrast."""
    rows = []
    for pairs in groups(memory, **filters):
        report = describe(pairs)
        fields = ("dataset", "model", "study", "split_id", "metric", "direction", "config",
                  "hypothesis", "reference", "mean_score", "mean_reference", "mean_gain",
                  "gain_sd", "outcomes", "distinct_completed_seeds", "cost")
        row = {name: report[name] for name in fields}
        row["ids"] = [t.id for t, _ in pairs]
        rows.append(row)
    return rows
