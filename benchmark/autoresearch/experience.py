"""Convert a known Discovery prefix to paired, validation-only experiment records."""

import hashlib
import re

from modelgrove import Trial
from modelgrove.memory.records import text

from . import challenge, engine, incumbents, study

# These labels describe mechanisms mentioned in the proposal, including ablations.
# They do not certify what the code implements or whether it helped.
_MECHANISMS = {
    "attention": r"attention|attentive|transformers?",
    "pooling": r"pool(?:ed|ing)?|aggregat(?:e|ed|ion)|averag(?:e|ing)",
    "position": r"position(?:s|al)?|coordinates?|relative offsets?",
    "residual": r"residuals?|skip connections?",
    "context": r"context(?:ual)?|neighborhoods?|windows?",
    "convolution": r"conv(?:olutions?|olutional|[12]d)?|cnns?",
    "gating": r"gate[ds]?|gating",
    "normalization": r"normali[sz](?:e[ds]?|ation|ing)|layernorm|batchnorm",
    "interaction": r"interact(?:s|ions?)?|products?|bilinear|feature cross(?:es)?",
    "distance": r"distances?|pairwise|proximity|nearest|radial",
    "width": r"width|wider|widen(?:ing)?|narrower",
    "sharing": r"shared|sharing|tied|tying|symmetric",
    "embedding": r"embeddings?",
    "projection": r"projections?|linear|affine",
    "calibration": r"calibrat(?:e[ds]?|ion|ing)|temperatures?",
    "mixture": r"mixtures?|mixing|blend(?:ed|ing)?",
    "regularization": r"regulari[sz](?:e[ds]?|ation|ing)|dropout|shrinkage",
    "frequency": r"frequenc(?:y|ies)|spectral|fourier",
}


def patterns(hypothesis):
    return [
        tag
        for tag, terms in _MECHANISMS.items()
        if re.search(rf"\b(?:{terms})\b", hypothesis, re.IGNORECASE)
    ]


def _check_prefix(task, rows):
    """Recheck the inputs to best_trial before trusting the recorded gains."""
    for i, row in enumerate(rows, 1):
        if (
            type(row["trial"]) is not int
            or row["trial"] != i
            or not text(row["hypothesis"])
        ):
            raise ValueError("Expected consecutive Discovery trials with hypotheses")
        candidate = row["candidate"]
        if i == 1:
            if candidate != {"config": task.baseline}:
                raise ValueError("Missing Discovery starter")
        elif set(candidate) != {"source"} or not text(candidate["source"]):
            raise ValueError("Expected a Discovery source proposal")
        if "error" in row:
            if (
                i <= 2
                or "validation" in row
                or row.get("eligible")
                or not text(row["error"])
            ):
                raise ValueError("Expected an unscored failed proposal")
            continue
        validation = row["validation"]
        incumbents.check_fit(validation, engine.VALIDATION)
        expected = engine.compare(task, rows[0]["validation"], validation)
        if any(row[k] != v for k, v in expected.items()):
            raise ValueError("Inconsistent Discovery validation comparison")
    if rows[1]["gain"] <= 0 or study.best_trial(task, rows[:2])["trial"] != 2:
        raise ValueError("Discovery incumbent must improve on the starter")


def records(run, *, study_name, through):
    """Yield one ledger row per seed, starting at the unpaired T2 incumbent.

    Slice before validating. Further trials and session-level selection or evaluation
    data are outside the information available when making this decision.
    """
    if type(through) is not int or through not in (4, 6, 8):
        raise ValueError("Expected a Discovery prefix through 4, 6 or 8")
    try:
        task = engine.TASKS[run["task"]]
        rows = run["trials"][:through]
        if task.suite != "discovery" or len(rows) != through:
            raise ValueError("Expected a complete Discovery prefix")
        _check_prefix(task, rows)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Malformed Discovery prefix") from exc

    for row in rows[1:]:
        step = row["trial"]
        source = row["candidate"]["source"]
        config = {
            "trial": step,
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        }
        # Both ideas in a pair were proposed against the same prior leader.
        if step > 2:
            before = 2 * ((step - 1) // 2)
            leader = study.best_trial(task, rows[:before])
            config["minimum"] = challenge.margin(
                task.metric, leader["validation"]["score"]
            )
        fits = {f["seed"]: f for f in row.get("validation", {}).get("fits", [])}
        for seed in engine.VALIDATION:
            run_id = f"{study_name}/{task.id}/{seed}"
            fit = fits.get(seed)
            yield Trial(
                id=f"{run_id}/T{step}",
                run=run_id,
                step=step,
                study=study_name,
                dataset=task.id,
                split_id=run["protocol"],
                model=task.family,
                seed=seed,
                metric=task.metric,
                direction="max" if task.metric == "ndcg@10" else "min",
                hypothesis=row["hypothesis"],
                patterns=patterns(row["hypothesis"]),
                config=config.copy(),
                conditions={"problem": task.problem},
                baseline=f"{run_id}/T{leader['trial']}" if step > 2 else None,
                status="completed" if fit else "failed",
                reason=row.get("error"),
                score=fit["score"] if fit else None,
                metrics={"elements": fit["parameters"] + fit["buffers"]} if fit else {},
                cost={"cpu_seconds": fit["cpu_seconds"]} if fit else {},
                curves={"loss": list(fit["loss"])} if fit and fit["loss"] else {},
            ).validate()
