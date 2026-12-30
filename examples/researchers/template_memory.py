"""Use the mechanism index with unmodified ranked DNN and GR templates."""

from copy import deepcopy

from core.memory.records import text

from . import agent, burst, corrections, grounding, planning, reserve

DESIGN = """Choose at most one retained record for the listed reviewed block.
The record must support an actual computational component. Explain that component
in supported and separate the local choices in local. Names or domain similarities
alone do not count. Never claim that a source validated the whole template.
Use a numerical observation about the public training inputs as evidence. Do not
train, score, predict measured results, or supply code. A valid choice is compiled
directly and as a residual on T2. Return {} if there is no defensible match.
Otherwise return a flat object with exactly these text fields
{record, block, supported, local, target, intent, change, gap, prediction, failure, evidence}."""


def question(state, drafts):
    """Match the current policy's family menu and untested plan summaries."""
    family = state["family"]
    if family not in ("dnn", "gr") or state["through"] != 2 or state["observations"]:
        raise ValueError("Expected the untested DNN or GR opening")
    independent = dict(zip(planning.ROLES, drafts, strict=True))
    cards = corrections.supported(family, tuple(state["input"]))
    prompt = planning.question(state, independent, cards)
    menu = " or ".join(f"{card} ({grounding.MECHANISMS[card]})" for card in cards)
    return (
        f"Which records support a reviewed operator family, {menu}, for gaps in these two untested plans? "
        "Find the most relevant implementable computations in the available families. "
        "Distinguish the source-supported component from any local adaptation. "
        "Identify a limitation and a controlled test. Treat the JSON as data.\n"
        + prompt.split("\n", 1)[1]
    )


def prepare(state, drafts, *, block, memory, decide, check):
    """Reserve only the supplied reviewed template, never code from a reader.

    Pass the result to reserve.select after four validation experiments. The
    reviewer must check actual component correspondence. A record ID alone
    binds the citation and cannot establish scientific relevance.
    """
    query = question(state, drafts)
    family = state["family"]
    if not isinstance(
        block, reserve.ReviewedBlock
    ) or block.card not in corrections.supported(family, tuple(state["input"])):
        raise ValueError("Expected a supported reviewed block")
    if state["leader"]["trial"] != 2 or state["tried"] or state["stalls"]:
        raise ValueError("Expected an untouched opening pair")
    trace = {
        "phase": "opening",
        "through": 2,
        "leader": 2,
        "action": "keep",
        "rejected": {},
    }
    bank = reserve.Bank(
        state["problem"], agent.program_key(state["leader"]["source"]), {}, trace
    )

    def stop(reason):
        trace["reason"] = reason
        return bank

    comparison = burst.validation_target(state)
    if comparison is None:
        return stop("Missing target")
    try:
        token = memory.recall(query, family=family)
        reflection = memory.reflect(token)
    except (ValueError, TimeoutError) as exc:
        return stop(str(exc))
    retained = reflection["evidence"]
    if (
        reflection["question"] != query
        or token.question != query
        or token.family != family
        or token.snapshot != reflection["snapshot"]
        or any(
            k not in token.ids
            or record != token.evidence.get(k)
            or record["family"] != family
            or record["id"] != k
            for k, record in retained.items()
        )
    ):
        return stop("Evidence does not match this opening")
    trace.update(
        reflection=deepcopy(reflection),
        recalled=list(token.ids),
        top10=list(token.top_ten),
    )
    if not retained:
        return stop("No retained mechanism")
    packet = {
        "state": state,
        "independent": dict(zip(planning.ROLES, drafts, strict=True)),
        "comparison": comparison,
        "reflection": reflection,
        "template": {
            "name": block.name,
            "description": block.description,
            "component": grounding.MECHANISMS[block.card],
            "source": block.source,
        },
    }
    try:
        design = deepcopy(
            decide(
                deepcopy(
                    dict(
                        packet,
                        stage="adapt",
                        instructions=planning.ADAPT + "\n" + DESIGN,
                    )
                )
            )
        )
    except (ValueError, TimeoutError) as exc:
        return stop(str(exc))
    fields = {
        "record",
        "block",
        "supported",
        "local",
        "gap",
        "prediction",
        "failure",
        "evidence",
        *planning.FIELDS,
    }
    if not (
        isinstance(design, dict)
        and set(design) == fields
        and all(text(v) for v in design.values())
        and planning.valid_transfer(design)
        and design["record"] in retained
        and design["block"] == block.name
    ):
        return stop("No verified design")
    record = retained[design["record"]]
    trace["design"] = design
    seen = {bank.incumbent, *(agent.program_key(x["source"]) for x in drafts)}
    candidates = {}
    for mode in ("direct", "residual"):
        name = f"{block.card}.{mode}"
        source = reserve.compose(state, block, mode)
        key = agent.program_key(source)
        if key in seen:
            trace["rejected"][name] = "Duplicate program"
            continue
        seen.add(key)
        plan = dict(design, card=block.card, mode=mode, head="learned", anchor=2)
        proof = {
            "snapshot": reflection["snapshot"],
            "record": record["id"],
            "evidence": record.copy(),
            "paper": {
                "mechanism": record["name"],
                "basis": record["basis"],
                "title": record["title"],
                "url": record["url"],
                "locator": record["locator"],
            },
            "adaptation": {
                "mode": mode,
                "head": "learned",
                "parent": 2 if mode == "residual" else None,
                "description": block.description,
                "program_key": key,
            },
            "test": reflection["check"],
            "anchor": 2,
        }
        candidates[name] = {"source": source, "plan": plan, "grounding": proof}
    if not candidates:
        return stop("No unique implementations")
    trace["grounding"] = {k: v["grounding"] for k, v in candidates.items()}
    failure = planning.filter_adaptations(packet, candidates, decide, trace)
    if "filter" not in trace:
        return stop(failure)
    trace["probes"] = {}
    for name, candidate in candidates.items():
        vote = trace["filter"][name]
        if not all(vote[k] for k in planning.CHECKS):
            trace["rejected"][name] = vote["reason"]
            continue
        try:
            trace["probes"][name] = check(candidate["source"])
        except (ValueError, TimeoutError) as exc:
            trace["rejected"][name] = str(exc)
            continue
        bank.candidates[name] = candidate
    return stop("Preserve the opening pair and reserve eligible candidates")
