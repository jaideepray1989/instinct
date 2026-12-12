"""Rebuild the offline example from the frozen validation logs. Run as a module."""
import ast
import csv
import gzip
import json
import re
from pathlib import Path

from benchmark.protocol import BATCH, DATA, EDITS, EPOCHS, EXAMPLES, bits
from modelgrove.graph import ASSETS, digest, union_graph
from modelgrove.memory.records import Sources, Trial, encode

ROOT = Path(__file__).resolve().parents[1]
REPO = "jaideepray1989/modelgrove"
REVISION = "e26b924f96013b1d021e0a06c23997b7595c01f6"
PILOT = "benchmark/native/results/pilot.csv"
GRID = "benchmark/results/validation.csv"
NATIVE = "benchmark/native/results/validation.jsonl.gz"
# Related reading, not a claim that a particular playbook caused an effect.
LINKS = {
    "history-window": ["recbole/window", "hstu/history_length"],
    "dropout": ["sasrec/dropout", "hstu/dropout"],
    "learning-rate": ["sasrec/lr", "recbole/optim"],
    "semantic-codes": ["rqvae/catalog"], "gru": ["recbole/gru"],
    "cosine": ["rqvae/distance"], "projection": ["colbert/projection"],
    "weight-sharing": ["splade/sharing"], "residual": ["hstu/architecture"],
    "pair-counts": ["hstu/scoring"], "title-similarity": ["pygaggle/minilm"],
    "popularity": ["hstu/scoring"], "recency": ["hstu/time"],
}
COMMON = ["history-window", "dropout", "learning-rate"]
OPTIONS = {"gr": ["semantic-codes", "gru"], "slm": ["cosine", "projection"],
           "dnn": ["weight-sharing", "residual"]}
PILOT_TAGS = {
    "base": ["starter"], "lr": ["learning-rate"], "long": ["history-window"],
    "pop": ["popularity"], "content": ["title-similarity", "cosine"],
    "pairs": ["pair-counts"], "balanced": ["pair-counts", "normalized-pairs"],
    "recent": ["pair-counts", "normalized-pairs", "recency"],
    "mixed": ["pair-counts", "normalized-pairs", "title-similarity", "popularity"],
}
# Native tags are a search aid inferred only from the agent's short description.
KEYWORDS = {
    "pair-counts": r"pair|co[- ]?occ|transition|co[- ]?vis", "recency": r"recent|recency|decay",
    "title-similarity": r"title|text|semantic", "popularity": r"pop\b|popular",
    "history-window": r"window|history|prefix", "cosine": r"cosine",
    "dropout": r"dropout", "gru": r"\bgru\b", "residual": r"residual",
    "weight-sharing": r"weight tying|tied weight|shared weight",
}


def load_json(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def data_info():
    info = load_json("benchmark/results/datasets.json")
    info.update(load_json("benchmark/native/results/auxiliary.json"))
    keys = ("users", "items", "train_pairs", "train_events", "val_targets",
            "val_cold_targets", "train_hash", "val_hash")
    return {domain: {key: data[key] for key in keys} for domain, data in info.items()}


def csv_rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as fp:
        yield from enumerate(csv.DictReader(fp), 2)


def program_files(path, seen):
    """Follow in-repository wave imports without executing a proposed model."""
    if path in seen:
        return
    seen.add(path)
    yield path
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        modules = []
        if isinstance(node, ast.ImportFrom):
            modules = [node.module]
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        for module in modules:
            if re.fullmatch("wave[1-4]", module or ""):
                other = Path(path).with_name(module + ".py").as_posix()
                yield from program_files(other, seen)


def records(study):
    datasets = data_info()
    src = Sources(ROOT, REPO, REVISION)
    rules = load_json("benchmark/native/results/interventions.json")

    def make(row, line, file, step, key, hypothesis, patterns, code, *, reference=None, **fields):
        dataset, model, seed = row["domain"], row["model"], int(row["seed"])
        stats = datasets[dataset]
        split = digest(encode([stats["train_hash"], stats["val_hash"]]).encode())
        conditions = dict(**stats, epochs=EPOCHS, examples_per_epoch=EXAMPLES,
                          batch_size=BATCH, optimizer="AdamW")
        exposure = []
        if study == "native":
            conditions.update(arm=row["arm"], cpu_cap_seconds=4, parameter_cap=1000000)
            # One agent saw validation feedback across all nine tasks in its session.
            exposure = list(DATA) + (["ml1m", "patio"] if row["arm"] == "memory" else [])
        run = f"{study}/{row.get('lab', seed)}/{dataset}/{model}"
        spans = [src.cite(file, line, line, kind="measurement"), *code]
        links = sorted({p for tag in patterns for p in LINKS.get(tag, [])})
        return Trial(id=f"{run}/{key}", run=run, step=step, dataset=dataset, split_id=split,
                     model=model, seed=seed, study=study, ordered=study == "native",
                     conditions=conditions, hypothesis=hypothesis, patterns=patterns, playbooks=links,
                     baseline=None if reference is None else f"{run}/{reference}",
                     sources=spans, exposure=exposure, **fields)

    if study == "pilot":
        # The archived descriptions use "As pairs" and "As balanced". Resolve those
        # references here so a single search hit contains the complete intervention.
        rules["balanced"] = ("At LR 0.01, use the last five items. Divide each directed training "
                             "pair count by sqrt((1 + prefix count)(1 + target count)). "
                             "Add 2 log(1 + 100 times the sum of normalized counts) at inference.")
        rules["recent"] = rules["balanced"].replace("five items", "three items for counting and scoring")
        rules["mixed"] = rules["balanced"] + " Also add 5 times title cosine and 0.3 log(1 + train item count)."
        for line, r in csv_rows(PILOT):
            edit = r["edit"]
            ref = {"base": None, "lr": "base"}.get(edit, "lr")
            yield make(r, line, PILOT, list(rules).index(edit)+1, edit, rules[edit], PILOT_TAGS[edit],
                       [src.cite("benchmark/native/pilot.py", 19, 85), src.cite("benchmark/models.py", 9)],
                       reference=ref, score=float(r["ndcg"]),
                       config=dict(edit=edit, lr=.003 if edit == "base" else .01))
    elif study == "grid":
        for line, r in csv_rows(GRID):
            recipe, family = int(r["recipe"]), r["model"]
            active = [i for i, bit in enumerate(bits(recipe)) if bit]
            options = COMMON + OPTIONS[family]
            idea = " ".join(EDITS[family][i] for i in active) or "Unmodified starter"
            curves = {k: [float(r[f"{k}_{i+1}"]) for i in range(EPOCHS)] for k in ("train_loss", "val")}
            yield make(r, line, GRID, recipe+1, recipe, idea, [options[i] for i in active] or ["starter"],
                       [src.cite("benchmark/models.py", 9), src.cite("benchmark/train.py", 54, 81)],
                       reference=0 if recipe else None, score=curves["val"][-1], curves=curves,
                       cost=dict(wall_seconds=float(r["seconds"])),
                       config=dict(recipe=recipe, parameters=int(r["parameters"]),
                                   lr=.01 if 2 in active else .003))
    elif study == "native":
        programs = {}
        with gzip.open(ROOT / NATIVE, "rt", encoding="utf-8") as fp:
            for line, raw in enumerate(fp, 1):
                r = json.loads(raw)
                trial = r["trial"]
                code = [src.cite("benchmark/models.py", 9)]
                if trial > 1:
                    path = f"benchmark/native/programs/{r['lab']}/wave{(trial-1)//5+1}.py"
                    if path not in programs:
                        programs[path] = [src.cite(p) for p in program_files(path, set())]
                    code = programs[path]
                idea = r.get("idea", "Model build timed out before the proposal was logged")
                tags = [k for k, pattern in KEYWORDS.items() if re.search(pattern, idea, re.I)]
                status = "completed"
                if "error" in r:
                    status = "timeout" if r["error"].startswith("TimeoutError") else "late"
                    if status == "late" and not r["error"].startswith("Late finish"):
                        raise ValueError(r["error"])
                config = {key: r[key] for key in ("lr", "params") if key in r}
                config.update(lab=r["lab"], trial=trial)
                yield make(r, line, NATIVE, trial, trial, idea, tags or ["starter" if trial == 1 else "custom"],
                           code, reference=1 if trial > 1 else None, config=config,
                           status=status, reason=r.get("error"), score=r["ndcg"],
                           metrics={k: r[k] for k in ("recall", "hit")} if status == "completed" else {},
                           cost=dict(cpu_seconds=r["cpu"]),
                           curves={"train_loss": r["losses"]} if "losses" in r else {})
    else:
        raise ValueError(study)


if __name__ == "__main__":
    ids = set(union_graph()["l2"])
    for study in ("pilot", "grid", "native"):
        target = ASSETS / f"memory-{study}.jsonl.gz"
        with target.open("wb") as out, gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as f:
            for trial in records(study):
                if set(trial.playbooks) - ids:
                    raise ValueError(trial.id)
                f.write((encode(trial.record()) + "\n").encode())
        print(target.name, target.stat().st_size)
