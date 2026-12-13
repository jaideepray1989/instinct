"""Generate equally sized sets of decisions and outcome rows, from two frozen KBs."""
from pathlib import Path
import shutil
import sys

from design import ARMS, FAMILIES, HERE, OUT, WORK, allocation, sha, write

sys.path.insert(0, str(HERE.parents[1]))
from modelgrove import ExperimentMemory
from modelgrove.graph import CATALOG, EXAMPLES, union_graph
from modelgrove.search import Index

QUERY = ("Improve next product ranking in sparse Amazon review history. How should we "
         "combine title, description, category, brand, time gaps, co-occurrence, "
         "normalized directional pair counts, shared reviewer graph and popularity?")

def brief(arm):
    names = EXAMPLES if arm == "original" else CATALOG
    graph = union_graph(names)
    matches = Index(graph).rank(QUERY, k=8)
    ids = [key for key,_ in matches]
    lines = ["# Prior implementation guidance", "Use as hypotheses. Validate transfer locally."]
    for key in ids:
        play = graph["l2"][key]
        lines.append(" ".join([key, play["question"], play["answer"], play["action"], play["check"]]))
    lines += ["# Auxiliary validation NDCG@10", "Three seeds per row, in GR / SLM / DNN order. "
              "Same five-epoch budget. Pilot uses ML1M or Amazon Patio. "
              "The lr reference is neural alone at 0.01. Mixed is identical to the starting formula in TASK.md. "
              "Rows identify the comparison point. Values are absolute scores on other data."]
    with ExperimentMemory() as db:
        db.seed("pilot")
        if arm == "expanded":
            db.seed("patio")
        if any({r.dataset,*r.exposure} & {"instruments","music"} for r in db.records()):
            raise ValueError("Target contamination")
        results = db.search(QUERY, k=200, related=ids)
        rows = db.compare()
        order = []
        for hit in results:
            key = (hit["study"],hit["dataset"],hit["config"]["edit"])
            if key not in order and key[2] not in ("base", "lr", "mixed"):
                order.append(key)
        for dataset in ("ml1m", "patio"):
            for edit in ("lr", "mixed"):
                subset = [r for r in rows if r["study"]=="pilot" and r["dataset"]==dataset
                          and r["config"]["edit"]==edit]
                values = {r["model"]: r["mean_score"] for r in subset}
                lines.append(f"{dataset} {edit} " + " / ".join(f"{values[m]:.5f}" for m in FAMILIES))
        for study, dataset, edit in order[:12]:
            subset = [r for r in rows if (r["study"],r["dataset"],r["config"]["edit"]) == (study,dataset,edit)]
            vals = {r["model"]: r["mean_score"] for r in subset}
            ref = subset[0]["reference"]["config"]["edit"]
            lines.append(f"{dataset} {edit} vs {ref} " + " / ".join(f"{vals[m]:.5f}" for m in FAMILIES)
                         + "  " + subset[0]["hypothesis"])
        assert len(order) >= 12 and len(ids)==8
    return "\n\n".join(lines)+"\n"


def setup():
    for arm in ARMS:
        text = brief(arm)
        (OUT/f"{arm}.md").write_text(text)
    for name, info in allocation().items():
        lab = WORK/"labs"/name
        lab.mkdir(parents=True, exist_ok=True)
        shutil.copy(HERE/"TASK.md", lab/"TASK.md")
        shutil.copy(OUT/(info["arm"]+".md"),lab/"KB.md")
        run=lab/"run"
        run.write_text("#!/bin/bash\nexport OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0\n"
                       f'exec "{sys.executable}" "{HERE}/engine.py" "$@"\n')
        run.chmod(0o755)
    write(OUT/"assignment.json", allocation())


if __name__=="__main__":
    setup()
