"""Matched architecture contrasts from the synthetic Search and Transfer controls.

Each comparison is within one donor task and changes one configuration axis.
The earlier trial is the reference. Keep both wins and losses on both public
validation seeds, including configurations that failed a size quality gate.
"""

import json
import math
from collections import defaultdict
from copy import deepcopy
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from statistics import mean

from benchmark.autoresearch import engine, study

RESULTS = Path(__file__).resolve().parents[1] / "autoresearch/results"
# The study used the first version of the Search tasks, which is now retired.
SOURCES = {"search": "retired-search.jsonl", "transfer": "search.jsonl"}
# Explicitly exclude all Plateau tasks and any underlying real inputs that could
# recur across suites. Pin the historical locks independently of the input file.
DONORS = frozenset(
    [
        "search.dnn.ad-fields",
        "search.dnn.bundle",
        "search.gr.basket-compression",
        "search.gr.lessons",
        "search.gr.session-turn",
        "search.sets.batch-defect",
        "search.slm.lag",
        "search.slm.marked",
        "search.slm.motif",
        "search.temporal.demand-cycle",
        "transfer.dnn.complements",
        "transfer.dnn.creative",
        "transfer.dnn.feedback",
        "transfer.dnn.novelty",
        "transfer.dnn.price-band",
        "transfer.dnn.promotion",
        "transfer.dnn.slate-scale",
        "transfer.gr.cross-store",
        "transfer.gr.intent-strength",
        "transfer.gr.query-history",
        "transfer.gr.replay",
        "transfer.gr.tail-sizes",
        "transfer.gr.uneven-time",
        "transfer.gr.weekly",
        "transfer.sets.contaminated",
        "transfer.sets.duplicate",
        "transfer.sets.freight",
        "transfer.sets.geometry",
        "transfer.slm.binding",
        "transfer.slm.consensus",
        "transfer.slm.first-last",
        "transfer.slm.frequency",
        "transfer.slm.induction",
        "transfer.slm.order",
        "transfer.slm.register",
        "transfer.slm.relative",
        "transfer.slm.repair",
        "transfer.slm.routing",
        "transfer.slm.switch",
        "transfer.tabular.load-coupling",
        "transfer.tabular.material-grades",
        "transfer.temporal.irregular",
        "transfer.temporal.lead-lag",
        "transfer.temporal.pulse-direction",
        "transfer.temporal.trend",
        "transfer.vision.beacon",
        "transfer.vision.disk-mask",
        "transfer.vision.fabric",
        "transfer.vision.marker-order",
        "transfer.vision.particle-count",
        "transfer.vision.rotated-stamps",
    ]
)
RECEIPT = "ad0f0442bdb9b32119c0441e0dc2ea27c3a327987f1fcd5bf70c4b3b31055979"


def _verify(run):
    key = run["task"]
    task = study.check_lock(run)
    trials = run["trials"]
    if (
        key not in DONORS
        or task.id != key
        or task.suite not in ("search", "transfer")
        or not task.source.startswith("Simulated ")
        or task.metric not in ("nll", "rmse", "accuracy", "ndcg@10")
        or len(trials) != engine.BUDGET
        or run["lock"]["invalid"]
        or run["lock"]["selected"] != run["lock"]["validation_best"]
    ):
        raise ValueError(f"Unexpected donor control {key}")
    grid = list(task.grid())
    for i, row in enumerate(trials, 1):
        cfg = row["candidate"]["config"]
        val = row["validation"]
        fits = val["fits"]
        expected = engine.compare(task, trials[0]["validation"], val)
        if (
            row["trial"] != i
            or cfg not in grid
            or [f["seed"] for f in fits] != list(engine.VALIDATION)
            or val["score"] != mean(f["score"] for f in fits)
            or not all(math.isfinite(f["score"]) for f in fits)
            or any(val[k] != f[k] for f in fits for k in ("parameters", "buffers"))
            or any(row[k] != v for k, v in expected.items())
        ):
            raise ValueError(f"Invalid validation trial {key} #{i}")
        grid.remove(cfg)
    return task


def _contrasts(task, trials):
    sign = -1 if task.metric in ("nll", "rmse") else 1
    for a, b in combinations(trials, 2):
        before, after = a["candidate"]["config"], b["candidate"]["config"]
        different = [k for k in before if before[k] != after[k]]
        if len(different) != 1:
            continue
        axis = different[0]
        left, right = a["validation"], b["validation"]
        yield {
            "donor": task.id,
            "axis": axis,
            "before": before[axis],
            "after": after[axis],
            "from_trial": a["trial"],
            "to_trial": b["trial"],
            "gains": [
                sign * (y["score"] - x["score"])
                for x, y in zip(left["fits"], right["fits"], strict=True)
            ],
            "metric": task.metric,
            "size_delta": engine.compare(task, left, right)["size_saving"],
        }


@lru_cache(maxsize=1)
def _archive():
    controls = {}
    for suite, name in SOURCES.items():
        for line in (RESULTS / name).read_text(encoding="utf-8").splitlines():
            run = json.loads(line)
            key = run["task"]
            if key not in DONORS or not key.startswith(suite + "."):
                continue
            if key in controls:
                raise ValueError(f"Duplicate donor {key}")
            controls[key] = run
    commitments = {key: run["commitment"] for key, run in controls.items()}
    if controls.keys() != DONORS or study.digest(commitments) != RECEIPT:
        raise ValueError("Unexpected synthetic donor panel or lock receipts")
    by_family = defaultdict(list)
    for key in sorted(controls):
        task = _verify(controls[key])
        by_family[task.family].extend(_contrasts(task, controls[key]["trials"]))
    return dict(by_family)


def records(family):
    """Return independent copies. Positive gains improve quality and positive size_delta saves elements."""
    return deepcopy(_archive().get(family, []))
