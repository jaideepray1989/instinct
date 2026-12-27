"""Six-policy experiment adapter. Operate on ordered, validation-only task blocks."""

from dataclasses import dataclass, replace
from functools import lru_cache

from benchmark.autoresearch import challenge, engine, experience
from modelgrove.memory.analysis import groups
from modelgrove.memory.coverage import mechanisms
from modelgrove.memory.evidence import Challenge, rank
from modelgrove.memory.records import text
from modelgrove.memory.utility_ranker import POLICIES, Application, rerank, reward
from modelgrove.search import BM25, terms

from .complementary import _papers
from .selective import history


@dataclass(frozen=True)
class Snapshot:
    applications: tuple = ()
    evidence: tuple = ()

    def extend(self, other):
        return Snapshot(
            self.applications + other.applications, self.evidence + other.evidence
        )


def publish(memory, run, edits, *, study):
    """Attach the pre-fit attribution to each applied slot in a complete task."""
    if len(edits) != 6 or len(run["trials"]) != 8:
        raise ValueError("Expected a complete six-edit session")

    def trials():
        for t in experience.records(run, study_name=study, through=8):
            if t.step == 2:
                yield t
                continue
            edit = edits[t.step - 3]
            measured = run["trials"][t.step - 1]
            if edit["hypothesis"] != measured["hypothesis"] or not text(
                edit["mechanism"]
            ):
                raise ValueError("Incorrect attribution for this trial")
            src = edit.get("applied")
            if src is not None and (not text(src) or t.step not in (6, 8)):
                raise ValueError("Only a triggered second slot can use memory")
            yield replace(
                t, config={**t.config, "mechanism": edit["mechanism"], "applied": src}
            )

    return memory.ingest(trials())["snapshot"]


def snapshot(memory, *, study, as_of, dataset=None, credit_all=False):
    """Read released paired trials. Optionally include independent edits in utility."""
    if type(credit_all) is not bool:
        raise ValueError("Expected a boolean credit_all")
    if not text(study) or type(as_of) is not int or not 0 <= as_of <= memory.snapshot():
        raise ValueError("Supply the study and a released snapshot")
    filters = {} if dataset is None else {"dataset": dataset}
    events = []
    documents = []
    for pairs in groups(memory, study=study, as_of=as_of, **filters):
        trial = pairs[0][0]
        if not trial.baseline or "mechanism" not in trial.config:
            continue
        if (
            len(pairs) != len(engine.VALIDATION)
            or {t.seed for t, _ in pairs} != set(engine.VALIDATION)
            or any(
                t.status != "completed"
                or not b
                or b.seed != t.seed
                or b.status != "completed"
                for t, b in pairs
            )
        ):
            continue
        sign = 1 if trial.direction == "max" else -1
        gains = [sign * (t.score - b.score) for t, b in pairs]
        value = reward(gains, trial.config["minimum"])
        tag = trial.config["mechanism"]
        if credit_all or trial.config.get("applied"):
            events.append(
                Application(
                    trial.dataset, trial.model, tag, value, tuple(trial.exposure)
                )
            )
        if value:
            documents.append(
                {
                    "id": f"{trial.dataset}/T{trial.step}",
                    "dataset": trial.dataset,
                    "exposure": trial.exposure,
                    "family": trial.model,
                    "tags": [tag],
                    "value": value,
                    "description": trial.hypothesis,
                    "question": trial.conditions["problem"],
                }
            )
    return Snapshot(tuple(events), tuple(documents))


@lru_cache(maxsize=1)
def papers():
    return tuple(
        {
            "id": "arXiv:" + p["arxiv"],
            "family": p["family"],
            "dataset": None,
            "exposure": [],
            "description": p["insight"],
            "question": p["question"],
            "value": 0,
            "tags": mechanisms(p["insight"]),
        }
        for p in _papers()
    )


def shortlist(
    knowledge, *, task, family, question, draft, choices, caution=(), performance=False
):
    """Link each distinct intervention to one compatible source before reranking.

    A negative observation warns against a repeated mechanism. It never becomes
    positive support for a change. Do not transfer training outcomes to systems plans.
    """
    target = task.strip().casefold()
    docs = list(papers())
    if not performance:
        docs.extend(
            d
            for d in knowledge.evidence
            if all(
                t.strip().casefold() != target for t in (d["dataset"], *d["exposure"])
            )
        )
    used = {s.casefold().strip() for s in draft}
    corpus = {i: d["description"] + " " + d["question"] for i, d in enumerate(docs)}
    relevance = BM25(corpus).score(question)
    result = []
    for index, opt in enumerate(choices):
        tag = opt["mechanism"]
        idea = opt["hypothesis"].strip()
        if (
            not idea
            or idea.casefold() in used
            or tag in caution
            or not text(opt.get("reason"))
        ):
            continue
        used.add(idea.casefold())
        tokens = set(terms(idea))
        matches = []
        for i, d in enumerate(docs):
            if tag not in d["tags"]:
                continue
            same = family == d["family"]
            words = set(terms(d["description"]))
            overlap = len(words & tokens) / max(1, len(words | tokens))
            if not same and not (overlap or relevance[i]):
                continue
            # Use small, comparable increments so transfer can change close calls.
            strength = (
                0.20 * same
                + 0.20 * relevance[i]
                + 0.20 * overlap
                + 0.05 * bool(d["value"])
            )
            matches.append((strength, d["value"], d["id"]))
        positive = [m for m in matches if m[1] >= 0]
        if not positive:
            continue
        support, _, citation = max(positive)
        contrary = max((m for m in matches if m[1] < 0), default=None)
        if contrary and contrary[0] > support:
            continue
        result.append(
            {
                "option": index,
                "mechanism": tag,
                "base": support,
                "source": citation,
                "warning": contrary[2] if contrary else None,
            }
        )
    return result


def choose(
    knowledge,
    *,
    task,
    family,
    question,
    draft,
    choices,
    trigger,
    policy,
    seed,
    key,
    caution=(),
    performance=False,
):
    """Apply a choice to P2 in Discovery, or append at most one reserve plan."""
    if policy not in POLICIES or type(trigger) is not bool:
        raise ValueError("Expected a known policy and boolean trigger")
    if len(draft) not in (2, 5):
        raise ValueError("Expected an independent pair or five original plans")
    result = {"trigger": trigger, "picked": None, "ranking": [], "basis": "independent"}
    if not trigger or policy == "plain":
        return result
    pool = shortlist(
        knowledge,
        task=task,
        family=family,
        question=question,
        draft=draft,
        choices=choices,
        caution=caution,
        performance=performance,
    )
    ranking = rerank(
        pool,
        () if performance else knowledge.applications,
        policy="evidence" if performance else policy,
        target=task,
        family=family,
        key=key,
        seed=seed,
    )
    result["ranking"] = [{**pool[r["index"]], **r} for r in ranking]
    if not ranking:
        return dict(result, basis="abstain")
    winner = result["ranking"][0]
    request = choices[winner["option"]]
    decision = rank(
        {
            "draft": draft,
            "trigger": True,
            "observations": {},
            "task": task,
            "question": question,
        },
        [request["hypothesis"]],
        review=Challenge(option="M1", slot=len(draft), reason=request["reason"]),
    )
    if decision["order"][-1] != "M1":
        return dict(result, basis=decision["basis"])
    return dict(
        result,
        picked=winner["option"],
        source=winner["source"],
        basis="append" if len(draft) == 5 else decision["basis"],
    )


def review_context(run, edits):
    """Return the common plateau trigger and mechanism vetoes before the next pair."""
    through = len(run["trials"])
    if through not in (4, 6) or len(edits) != through - 2:
        raise ValueError("Review only before pair two or three")
    task, stalls, prior = history(run, through)
    warnings = set()
    for row in prior:
        ref = run["trials"][row["reference"] - 1]
        if (
            reward(
                row["gains"], challenge.margin(task.metric, ref["validation"]["score"])
            )
            == -1
        ):
            warnings.add(edits[row["id"] - 3]["mechanism"])
    return task, bool(stalls), warnings


def discovery(run, edits, slate, knowledge, *, policy, seed):
    task, trigger, warnings = review_context(run, edits)
    through = len(run["trials"])
    return choose(
        knowledge,
        task=task.id,
        family=task.family,
        question=task.problem,
        draft=[r["hypothesis"] for r in slate[:2]],
        choices=slate[2:],
        trigger=trigger,
        policy=policy,
        seed=seed,
        key=f"T{through}",
        caution=warnings,
    )


def plan(
    knowledge,
    *,
    task,
    family,
    question,
    draft,
    choices,
    track,
    earlier_hits,
    policy,
    seed,
):
    """Route an additive plan from prior top-1 outcomes in the same family.

    Keep all five independent ideas. Never train utility on proposal matches.
    """
    from modelgrove.memory.selective import consecutive_misses

    if track not in ("quality", "performance") or len(draft) != 5:
        raise ValueError("Expected five ideas and a known objective")
    decision = choose(
        knowledge,
        task=task,
        family=family,
        question=question,
        draft=draft,
        choices=choices,
        trigger=consecutive_misses(earlier_hits) >= 2,
        policy=policy,
        seed=seed,
        key="plan",
        performance=track == "performance",
    )
    selected = list(draft)
    if decision["picked"] is not None:
        selected.append(choices[decision["picked"]]["hypothesis"])
    return dict(decision, selected=selected)
