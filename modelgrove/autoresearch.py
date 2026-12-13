"""A two-round search adapter for a coding agent and a validation evaluator."""
from copy import deepcopy

from .critique import _names, _scope, reflect
from .memory.records import encode, text
from .reflection import _matches


def _prepare(ideas):
    # Check the whole batch before any of its trials consume compute.
    batch = list(ideas)
    if len(batch) != 3:
        raise ValueError("Supply three proposals per round")
    for idea in batch:
        if (not isinstance(idea, dict) or set(idea) - {"hypothesis", "config", "decision"}
                or not text(idea.get("hypothesis")) or not isinstance(idea.get("config"), dict)):
            raise ValueError("Each proposal needs a hypothesis and configuration")
        _names(idea["config"].get("signals"))
    if (len({i["hypothesis"].strip().casefold() for i in batch}) != 3
            or len({encode(i["config"]) for i in batch}) != 3):
        raise ValueError("Submit three distinct proposals")
    return deepcopy(batch)


def search(question, *, memory, starter, propose, evaluate, scope=None, baseline=None, k=2):
    """Ask for three independent edits, validate, then ask for three follow-ups.

    propose(question, history, evidence) returns three dictionaries with hypothesis
    and config (including signals), and optionally a Reflect decision per follow-up.
    evaluate(config) returns a validation score. Use a fresh ordered run for each
    search. Omit scope for an unaided search. Evaluation errors are logged and raised.
    """
    base = memory.get(starter)
    if (not base.ordered or base.status != "completed" or base.baseline or base.playbooks
            or any(p.startswith("reflect:") for p in base.patterns)
            or len(list(memory.records(run=base.run))) != 1):
        raise ValueError("Start with a fresh ordered run containing only the blind starter")
    _names(base.config.get("signals"))
    if not text(question) or not callable(propose) or not callable(evaluate):
        raise ValueError("Supply a question and proposal and evaluation callbacks")
    if scope is not None:
        _scope(scope)
        if not isinstance(baseline, dict) or not baseline or not _matches(base.config, baseline):
            raise ValueError("Supply the matching reference configuration for critique")
        if type(k) is not int or not 1 <= k <= 20:
            raise ValueError("Expected 1 to 20 candidates")

    history = [base]
    evidence = None
    chosen = {}
    best = max if base.direction == "max" else min
    for wave in (1, 2):
        incumbent = best(history, key=lambda t: t.score)
        if wave == 2 and scope is not None:
            args = dict(mode="critique", scope=scope, baseline=baseline, run=base.run,
                        memory=memory, as_of=memory.snapshot(), dataset=base.dataset,
                        model=base.model, metric=base.metric, direction=base.direction,
                        conditions=base.conditions, k=k)
            evidence = reflect(question, **args)

        batch = _prepare(propose(question, deepcopy(history), deepcopy(evidence)))
        prepared = []
        for i, idea in enumerate(batch, len(history)):
            ident = f"{base.id}/{i}"
            fields = {"patterns": ["independent"]} if wave == 1 else {}
            if idea.get("decision") is not None:
                if evidence is None:
                    raise ValueError("No evidence was supplied for this round")
                result = reflect(question, **args, decision=idea["decision"])["decision"]
                fields = result["trial_fields"] or {}
                chosen[ident] = result
            prepared.append((ident, idea, fields))

        for ident, idea, fields in prepared:
            with memory.track(id=ident, run=base.run, step=base.step + len(history),
                              baseline=incumbent.id, dataset=base.dataset, split_id=base.split_id,
                              model=base.model, seed=base.seed, metric=base.metric, direction=base.direction,
                              study=base.study, conditions=base.conditions, exposure=base.exposure,
                              hypothesis=idea["hypothesis"], config=idea["config"], **fields) as trial:
                trial.finish(evaluate(deepcopy(idea["config"])))
            history.append(memory.get(ident))

    return dict(winner=best(history, key=lambda t: t.score).id, independent_winner=incumbent.id,
                evidence=evidence, decisions=chosen, trials=[t.id for t in history])
