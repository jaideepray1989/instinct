"""Validate live wave snapshots, publish the submissions and lock all choices without test data."""
import ast
import gzip
import json
import shutil
from pathlib import Path

from engine import ARMS, SEEDS, TASKS, CPU_CAP, sha
from provision import CODES, LAB

OUT = Path("results")
PROGRAMS = Path("programs")


def check_program(path):
    allowed = {"torch", "numpy", "math", "functools", "starter", "models", "protocol", "typing",
               "collections", "itertools", "dataclasses", "copy", "statistics", "operator", "random",
               "wave1", "wave2", "wave3", "wave4"}
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            for target in node.names:
                assert target.name.split(".")[0] in allowed, (path, target.name)
        if isinstance(node, ast.ImportFrom):
            assert node.module.split(".")[0] in allowed, (path, node.module)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in ("open", "eval", "exec", "__import__", "compile"), path


def freeze():
    rows, choices, hashes, baseline = [], [], {}, {}
    for arm in ARMS:
        for run, seed in enumerate(SEEDS, 1):
            lab = CODES[arm]+str(run)
            source = LAB/lab
            dest = PROGRAMS/lab
            dest.mkdir(exist_ok=True, parents=True)
            assert sha(source/"starter.py") == sha("../models.py")
            assert sha(source/"protocol.py") == sha("../protocol.py")
            assert sha(source/"TASK.md") == sha("TASK.md")
            history = {key: [] for key in TASKS}
            for wave in range(1, 5):
                path = source/f"wave{wave}.py"
                check_program(path)
                batch = json.loads((source/f"scores{wave}.json").read_text())
                assert batch["source"] == sha(path)
                hashes[str(dest/path.name)] = sha(path)
                shutil.copyfile(path, dest/path.name)
                for r in batch["rows"]:
                    key = r["domain"], r["model"]
                    assert r["seed"] == seed and (r["trial"]-1)//5+1 == wave
                    assert r["trial"] == len(history[key])+1
                    assert (r["ndcg"] is None) == ("error" in r)
                    if r["trial"] == 1:
                        assert baseline.setdefault((seed, *key), r["ndcg"]) == r["ndcg"]
                        assert r["ndcg"] is not None
                    if r["ndcg"] is not None and r["cpu"] > CPU_CAP:
                        r["late_ndcg"], r["ndcg"] = r["ndcg"], None
                        r["error"] = "Late finish over CPU cap"
                    history[key].append(r)
                    rows.append(dict(lab=lab, arm=arm, run=run, **r))
            notes = source/"notes.md"
            if notes.exists():
                shutil.copyfile(notes, dest/"notes.md")
            for (d, f), seq in history.items():
                assert len(seq) == 20
                good = [r for r in seq if r["ndcg"] is not None]
                picks = {str(b): max((r for r in good if r["trial"] <= b),
                                      key=lambda x: x["ndcg"])["trial"] for b in (5, 10, 15, 20)}
                choices[f"{lab}/{d}/{f}"] = picks
    raw = OUT/"validation.jsonl.gz"
    raw.write_bytes(gzip.compress("".join(json.dumps(r, separators=(",", ":"))+"\n"
                                           for r in rows).encode(), mtime=0))
    for p in ["PLAN.md", "LIMITS.md", "TASK.md", "PROMPT.txt", "engine.py", "provision.py", "freeze.py",
              "refit.py", "pilot.py", "../models.py", "../train.py", "../protocol.py",
              "../results/datasets.json", "results/outcome_graph.json", "results/pilot.csv", str(raw)]:
        hashes[p] = sha(p)
    lock = dict(hashes=hashes, choices=choices, ids=CODES)
    (OUT/"selection.json").write_text(json.dumps(lock, indent=1)+"\n")
    print(len(rows), "scored or failed trials,", len(choices), "finalists")


if __name__ == "__main__":
    freeze()
