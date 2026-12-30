"""Try a grounded hypothesis early and use seed agreement to allocate the next pair."""

from copy import deepcopy

from core.memory.records import text

from .. import corrections, grounding, planning, reserve

HYPOTHESES = ("core", "context")
REGIMES = ("tight", "balanced", "flexible")

ADAPT = """Compare two local hypotheses for this specific pair of independent plans.
Choose which to try first at balanced strength. For each hypothesis explain a
different gap or assumption it tests relative to an opening plan. Use descriptive
evidence from training inputs only. Keep the distinction between a cited
mechanism and the local implementation. Do not claim any measured benefit.
Return exactly {first: core or context, observation: text, core: plan, context: plan}
where each plan has target, intent, change, prediction and risk, all nonempty text.
Use {} if the evidence cannot support the proposed contrast."""

CHECK = """Review the two structural hypotheses separately, including all three
settings of each. Check whether each actual program addresses the task, meaningfully
changes a stated plan, implements the cited mechanism within its scope and avoids
shortcuts. No performance ranking or execution. Reject the hypothesis if any
of its three programs fails. A poor prediction alone is not grounds to reject.
Return a mapping of each of core and context to
{task_fit:bool,plan_fit:bool,mechanism_fit:bool,reason:short text}."""


def variants(task_id):
    from . import dnn, gr

    parts = task_id.split(".")
    if len(parts) != 3 or parts[0] != "discovery" or parts[1] not in ("dnn", "gr"):
        raise ValueError("Expected a DNN or GR Discovery task")
    registry = dnn if parts[1] == "dnn" else gr
    return {h: {k: registry.block(task_id, h, k) for k in REGIMES} for h in HYPOTHESES}


def design(task_id, state, drafts, memory, decide):
    """Only the original plan summaries and public inputs reach the reader."""
    if state["through"] != 2 or state["observations"] or state["tried"]:
        raise ValueError("An untouched opening is required")
    independent = dict(zip(planning.ROLES, drafts, strict=True))
    choices = variants(task_id)
    family, shape = state["family"], tuple(state["input"])
    cards = corrections.supported(family, shape)
    question = planning.question(state, independent, cards)
    token = memory.recall(question)
    reflection = memory.reflect(token)
    retained = grounding.retained(token, reflection, question)
    allowed = grounding.branches(family, shape, cards, retained, True)
    card = choices["core"]["balanced"].card
    trace = {"reflection": reflection, "anchor": card}
    if card not in allowed:
        trace["reason"] = "Missing primary paper"
        return {}, trace
    if any(b.card != card for m in choices.values() for b in m.values()):
        raise ValueError("Mixed paper anchors")
    packet = {
        "state": state,
        "independent": independent,
        "reflection": reflection,
        "mechanisms": {card: grounding.MECHANISMS[card]},
        "variants": {
            h: {k: v.description for k, v in m.items()} for h, m in choices.items()
        },
    }
    plan = planning.adapt(packet, decide, ADAPT)
    if not _valid(plan):
        trace["reason"] = "No supported adaptation"
        return {}, trace
    trace["adaptation"] = plan
    sources = {
        h: {k: reserve.compose(state, b, "direct") for k, b in m.items()}
        for h, m in choices.items()
    }
    if len({s for family in sources.values() for s in family.values()}) != 6:
        raise ValueError("Expected six distinct implementations")
    check = decide(
        deepcopy(
            dict(
                packet, stage="filter", instructions=CHECK, plan=plan, programs=sources
            )
        )
    )
    trace["filter"] = deepcopy(check)
    if not isinstance(check, dict) or set(check) != set(HYPOTHESES):
        trace["reason"] = "Incomplete review"
        return {}, trace
    menu = {}
    for h in HYPOTHESES:
        verdict = check[h]
        if not (
            isinstance(verdict, dict)
            and set(verdict) == {*planning.CHECKS, "reason"}
            and text(verdict["reason"])
            and all(verdict[k] is True for k in planning.CHECKS)
        ):
            continue
        for k, b in choices[h].items():
            menu[h, k] = {
                "source": sources[h][k],
                "idea": b.name,
                "hypothesis": b.description,
            }
    return menu, trace


def _valid(plan):
    return (
        isinstance(plan, dict)
        and set(plan) == {"first", "observation", *HYPOTHESES}
        and plan["first"] in HYPOTHESES
        and text(plan["observation"])
        and all(
            isinstance(plan[h], dict)
            and set(plan[h]) == {"target", "intent", "change", "prediction", "risk"}
            and planning.valid_transfer(plan[h])
            and all(text(s) for s in plan[h].values())
            for h in HYPOTHESES
        )
    )


def gains(incumbent, trial):
    """Compute paired ranking gains, rejecting unpaired or duplicated fits."""

    def values(row):
        fits = row["validation"]["fits"]
        result = {v["seed"]: v["score"] for v in fits}
        if len(fits) != 2 or len(result) != 2:
            raise ValueError("Two distinct fits required")
        return result

    base, actual = values(incumbent), values(trial)
    if base.keys() != actual.keys():
        raise ValueError("Unmatched seeds")
    return [actual[k] - base[k] for k in sorted(base)]


def schedule(first, completed, margin):
    """Rank untested implementations using only feedback from completed pairs."""
    if first not in HYPOTHESES or len(completed) not in (0, 2, 4):
        raise ValueError("Choose the next pair after zero, two or four edits")
    other = next(h for h in HYPOTHESES if h != first)
    if not completed:
        return [(first, "balanced"), (other, "balanced")]
    result = {}
    for key, diffs in completed:
        if key and key[0] in HYPOTHESES:
            result[key] = min(diffs)

    def score(h):
        return max((v for (i, _), v in result.items() if i == h), default=float("-inf"))

    order = sorted([first, other], key=score, reverse=True)

    def proposals(h):
        regime = "tight" if score(h) >= 0 else "flexible"
        alt = "flexible" if regime == "tight" else "tight"
        return [(h, regime), (h, alt)]

    if len(completed) == 2:
        return [(other, "balanced"), *proposals(first), *proposals(other)]
    # Prefer an untested setting of each family if their results are close.
    a, b = (proposals(h) for h in order)
    if score(order[0]) - score(order[1]) > margin:
        return a + b
    return [a[0], b[0], a[1], b[1]]


def shortlist(trials, keys, margin):
    """Select a simple improvement within one practical margin of the best floor."""
    if len(keys) != 6 or len(trials) != 8 or margin <= 0:
        raise ValueError("Requires six edits and a positive practical margin")
    scores = []
    for key, trial in zip(keys, trials[2:], strict=True):
        if not trial.get("eligible"):
            continue
        floor = min(gains(trials[1], trial))
        scores.append(
            {
                "trial": trial["trial"],
                "floor": floor,
                "regime": key[1] if key else "flexible",
                "size": trial["validation"]["parameters"]
                + trial["validation"]["buffers"],
            }
        )
    peak = max((s["floor"] for s in scores), default=0)
    eligible = [
        s for s in scores if s["floor"] > 0 and s["floor"] >= peak - margin - 1e-12
    ]
    chosen = 2
    if eligible:
        chosen = min(
            eligible,
            key=lambda s: (
                REGIMES.index(s["regime"]),
                s["size"],
                -s["floor"],
                s["trial"],
            ),
        )["trial"]
    return {"selected": chosen, "margin": margin, "checks": scores}


def run(task_id, *, drafts, fallbacks, memory, decide):
    """Fit exactly six edits. Call only with trusted draft and fallback programs."""
    from benchmark.autoresearch import challenge, engine, study

    from .. import agent_run

    task = engine.TASKS[task_id]
    session = challenge.start(task)
    state = agent_run._state(session, ["incumbent"], [], diagnostics=True)[0]
    menu, trace = design(task_id, state, drafts, memory, decide)
    for v in menu.values():
        agent_run.probe(task, v["source"])
    return execute(task, session, drafts, fallbacks, menu, trace, study.attempt)


def execute(task, session, drafts, fallbacks, menu, trace, attempt):
    """Replay and live operators use the same pair boundaries and explicit lock."""
    from benchmark.autoresearch import challenge, study

    from ..agent import program_key

    if len(session["trials"]) != 2 or task.metric != "ndcg@10" or len(drafts) != 2:
        raise ValueError("Expected an opening pair on a ranking task")
    remaining = iter([drafts[1], *fallbacks])
    completed = []
    used = {
        program_key(r["candidate"]["source"])
        for r in session["trials"]
        if "source" in r["candidate"]
    }
    first = trace.get("adaptation", {}).get("first", "core")
    margin = challenge.margin(task.metric, session["trials"][1]["validation"]["score"])
    trail = []
    while len(completed) < 6:
        order = schedule(first, completed, margin)
        pair = []
        if not completed:
            pair.append((None, drafts[0]))
            used.add(program_key(drafts[0]["source"]))
        for key in order:
            if len(pair) == 2:
                break
            if key not in menu:
                continue
            proposal = menu[key]
            digest = program_key(proposal["source"])
            if digest in used:
                continue
            pair.append((key, proposal))
            used.add(digest)
        while len(pair) < 2:
            candidate = next(remaining, None)
            if candidate is None:
                raise ValueError("Not enough distinct independent fallback drafts")
            digest = program_key(candidate["source"])
            if digest in used:
                continue
            pair.append((None, candidate))
            used.add(digest)
        for key, draft in pair:
            trial = attempt(session, {"source": draft["source"]}, draft["hypothesis"])
            if not trial.get("eligible"):
                raise ValueError(f"Ineligible proposal in slot {len(completed) + 1}")
            diffs = gains(session["trials"][1], trial)
            completed.append((key, diffs))
            trail.append(
                {
                    "idea": draft["idea"],
                    "key": list(key) if key else None,
                    "gains": diffs,
                }
            )
    select = shortlist(session["trials"], [k for k, _ in completed], margin)
    challenge.check(session, require_edit=True)
    study.lock(session, pick=select["selected"])
    study.check_lock(session)
    return {"run": session, "design": trace, "edits": trail, "selection": select}
