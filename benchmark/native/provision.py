"""Prepare isolated research folders. Model code only receives a training dictionary."""
import csv
import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from engine import ROOT, ARMS, SEEDS, sha
sys.path.insert(0, str(ROOT.parents[1]))
from modelgrove.graph import EXAMPLES, load, verify, indexes, link, digest, validate

LAB = ROOT / ".work" / "labs"
CODES = dict(zip(ARMS, "JQHU"))


def cards():
    graph = dict(repo="auxiliary", l1={}, l2={}, evidence={}, edges=[], reverse_edge_indices={})
    rules = json.loads(Path("results/interventions.json").read_text())
    with Path("results/pilot.csv").open() as fp:
        pack = list(csv.DictReader(fp))
    lines = Path("results/pilot.csv").read_text().splitlines()
    for model in ["gr", "slm", "dnn"]:
        root = f"exp-{model}"
        q = f"Which interventions improved next-item {model.upper()} in a short training budget?"
        graph["l1"][root] = dict(id=root, question=q)
        for edit in rules:
            if edit == "base":
                continue
            ref = "base" if edit == "lr" else "lr"
            sub = f"{root}-{edit}"
            claims = []
            for domain in ["ml1m", "patio"]:
                def extract(e):
                    return [(i, float(r["ndcg"])) for i, r in enumerate(pack, 2)
                            if r["domain"] == domain and r["model"] == model and r["edit"] == e]
                a, b = extract(ref), extract(edit)
                delta = [y-x for (_, x), (_, y) in zip(a, b)]
                msg = (f"{domain} vs {ref}, mean validation NDCG@10 change {mean(delta):+.5f}, "
                       f"per seed {', '.join(f'{x:+.5f}' for x in delta)}.")
                claims.append(msg)
                key = f"{sub}-{domain}"
                spans = [dict(path="results/pilot.csv", first=i, last=i,
                              span_sha256=digest(lines[i-1].encode())) for i, _ in a+b]
                graph["evidence"][key] = dict(id=key, title=rules[edit], claim=msg, kind="measurement",
                    limit="Three seeds on an auxiliary dataset. Validate transfer locally.", spans=spans)
                link(graph, sub, key, "supported_by", "Matched measurements")
            graph["l2"][sub] = dict(id=sub, question=f"Should I try {edit}?", answer=" ".join(claims),
                                     action=rules[edit], check="Check ranking on the local validation set.")
            link(graph, root, sub, "routes_to", edit)
    validate(graph)
    return graph


def export(graph, path):
    parents, refs = indexes(graph)
    lines = []
    for key, book in graph["l2"].items():
        questions = [graph["l1"][p]["question"] for p in sorted(parents[key])]
        evidence = [graph["evidence"][i] for i in sorted(refs[key])]
        lines.append(f"## {key} | {' '.join(questions)}\n{book['question']} {book['answer']}\n"
                     f"Action: {book['action']} Check: {book['check']}")
        for card in evidence:
            lines.append(f"{card['id']} {card['claim']} {card['limit']}")
    path.write_text("\n".join(lines)+"\n")


def setup(sources):
    LAB.mkdir(exist_ok=True, parents=True)
    history = cards()
    Path("results/outcome_graph.json").write_text(json.dumps(history, indent=1)+"\n")
    graphs = {name: load(name) for name in EXAMPLES}
    for name, g in graphs.items():
        verify(g, sources / name)
    for arm in ARMS:
        for run in range(1, len(SEEDS)+1):
            folder = LAB/f"{CODES[arm]}{run}"
            folder.mkdir(exist_ok=True)
            shutil.copyfile("TASK.md", folder/"TASK.md")
            shutil.copyfile("../models.py", folder/"starter.py")
            shutil.copyfile("../protocol.py", folder/"protocol.py")
            cmd = folder/"run"
            cmd.write_text("#!/bin/bash\nexport OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "
                           f"PYTHONHASHSEED=0\nexec {sys.executable} {ROOT}/engine.py \"$@\"\n")
            cmd.chmod(0o755)
            if arm == "raw":
                for name, graph in graphs.items():
                    for p in graph["source_sha256"]:
                        dest = folder/"sources"/name/p
                        dest.parent.mkdir(exist_ok=True, parents=True)
                        shutil.copyfile(sources/name/p, dest)
            if arm in ("graph", "memory"):
                ref = folder/"references"
                ref.mkdir(exist_ok=True)
                for n, graph in graphs.items():
                    export(graph, ref/f"{n}.md")
                if arm == "memory":
                    export(history, ref/"outcomes.md")
                    (ref/"study.md").write_text(
                        "Auxiliary measurements come from MovieLens 1M (first 1600 users) and Amazon Patio. "
                        "Same starter, training budget, split logic, three other training seeds. "
                        "The reference called lr is starter at 0.01. Changes apply at inference unless specified. "
                        "Treat these as hypotheses.\n")


if __name__ == "__main__":
    setup(Path(sys.argv[1]))
