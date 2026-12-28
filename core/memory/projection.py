"""Serialize an evidence graph with a portable, line-addressable validation ledger."""
from pathlib import Path

from ..graph import digest, link, save, validate
from .analysis import describe, groups
from .records import encode, permalink


def project(memory, path, **filters):
    target = Path(path)
    sidecar = target.with_suffix(".trials.jsonl")
    if target == sidecar or sidecar.exists() or target.exists():
        raise ValueError("Choose new graph and trial filenames")
    graph = dict(repo="experiments", l1={}, l2={}, evidence={}, edges=[], reverse_edge_indices={})
    selected = list(groups(memory, **filters))
    keep = memory.dependencies(t for pairs in selected for t, _ in pairs)
    lines = []
    spans = {}
    for trial in memory.records():
        if trial.id in keep:
            raw = encode(trial.record())
            lines.append(raw)
            spans[trial.id] = dict(path=sidecar.name, first=len(lines), last=len(lines),
                                   span_sha256=digest(raw.encode()))

    def evidence(t):
        card = "record/" + t.id
        if card in graph["evidence"]:
            return card
        claim = f"{t.metric} = {t.score}" if t.score is not None else f"{t.status}. {t.reason}"
        graph["evidence"][card] = dict(id=card, title=f"{t.dataset} {t.model} seed {t.seed} · {t.hypothesis}",
                                       claim=claim, limit=f"Validation only. {t.study}, {t.split_id}.",
                                       spans=[spans[t.id]], cost=t.cost, curves=t.curves, config=t.config,
                                       conditions=t.conditions, sources=[permalink(s) for s in t.sources])
        return card

    for pairs in selected:
        t, base = pairs[0]
        report = describe(pairs)
        l1 = "scope/" + digest(encode([t.study, t.dataset, t.split_id, t.model, t.metric, t.direction]).encode())
        l2 = "experiment/" + t.id
        question = f"How did {t.model} change {t.metric} on {t.dataset} in {t.study}?"
        graph["l1"][l1] = dict(id=l1, question=question)
        outcomes = ", ".join(f"{n} {label}" for label, n in report["outcomes"].items())
        answer = f"{report['completed']}/{len(pairs)} completed ({outcomes})."
        if report["mean_score"] is not None:
            answer += f" Mean validation {t.metric} {report['mean_score']:.6g}."
        if report["mean_gain"] is not None:
            answer += (f" The reference averaged {report['mean_reference']:.6g}. "
                       f"Mean gain was {report['mean_gain']:+.6g}.")
        if report["completed"] < len(pairs):
            answer += " " + " ".join(sorted({r.reason for r, _ in pairs if r.reason}))
        graph["l2"][l2] = dict(id=l2, question=f"What happened on {t.dataset} with {t.model} and "
                               f"{' '.join(t.patterns)}?", answer=answer, action=t.hypothesis,
                               check="Repeat on the target split with matched seeds and compute.",
                               reference=report["reference"], cost=report["cost"],
                               outcomes=report["outcomes"], mean_gain=report["mean_gain"],
                               gain_sd=report["gain_sd"], patterns=t.patterns, playbooks=t.playbooks)
        link(graph, l1, l2, "routes_to", "Same study, dataset, split, model and metric")
        linked = set()
        for row, ref in pairs:
            link(graph, l2, evidence(row), "supported_by", "Observed trial")
            if ref and ref.id not in linked:
                link(graph, l2, evidence(ref), "qualified_by", "Within-run reference")
                linked.add(ref.id)
    validate(graph)
    data = ("\n".join(lines) + "\n").encode()
    graph["source_sha256"] = {sidecar.name: digest(data)}
    target.parent.mkdir(parents=True, exist_ok=True)
    with sidecar.open("xb") as fp:
        fp.write(data)
    try:
        save(target, graph)
    except BaseException:
        sidecar.unlink()
        raise
    return dict(graph=str(target), trials=str(sidecar), **{k: len(graph[k]) for k in ("l1", "l2", "evidence")})
