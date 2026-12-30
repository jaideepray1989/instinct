"""Trusted local operator for the paired implementation agent. CPU only."""

import argparse
import json
from copy import deepcopy
from functools import partial
from pathlib import Path

import torch

from benchmark.autoresearch import challenge, engine, study
from benchmark.combined.selective import history as observations
from core.memory.research import ResearchMemory

from . import agent, burst, corrections, reserve, specialists
from .policies import ada_invent

DATA = Path(__file__).parents[1] / "research_memory" / "data"


def burst_tasks():
    """The five-family thread-burst cohort, including tasks that never stall."""
    return sorted(
        k
        for k, task in engine.TASKS.items()
        if task.suite == "discovery" and task.family in burst.FAMILIES
    )


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def probe(task, source):
    """Exercise a trusted composition on training inputs, without fitting or labels."""
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(712)
            x = engine.public_data(task.id, "train")[0][:8].clone()
            net = engine.build(task, {"source": source}).eval()
            params, buffers = engine.size(net)
            out = net(x)
            _require(torch.isfinite(out).all(), "Nonfinite output")
            if hasattr(net, "parent"):
                with torch.no_grad():
                    base = net.parent(x)
                    delta = net.correction(x)
                    _require(
                        delta.shape == base.shape and not delta.count_nonzero(),
                        "Branch is not zero at initialization",
                    )
                    _require(
                        torch.allclose(base, out, atol=1e-5),
                        "Changed initial parent prediction",
                    )
            else:
                width = {
                    "dnn": 16,
                    "gr": 64,
                    "sets": 1,
                    "tabular": 1,
                    "slm": 2,
                    "temporal": 1,
                    "vision": 64,
                }
                _require(
                    out.shape == (len(x), width.get(task.family)),
                    "Incorrect challenger output shape",
                )
                base = out.detach().clone()
            (out * torch.randn_like(out)).mean().backward()
            weights = net.correction.readout.weight
            _require(
                weights.grad is not None and weights.grad.abs().sum() > 0,
                "Disconnected correction",
            )
            _require(
                all(
                    torch.isfinite(p.grad).all()
                    for p in net.parameters()
                    if p.grad is not None
                ),
                "Nonfinite gradient",
            )
            # Invariance checks at zero are vacuous. Intervene on the disposable
            # readout, then check the complete model a second time.
            with torch.no_grad():
                weights.normal_(0, 0.1)
                active = net(x)
                _require(
                    torch.isfinite(active).all() and not torch.allclose(active, base),
                    "Inactive correction",
                )
                if task.family == "dnn" and not hasattr(net, "parent"):
                    _require(
                        torch.allclose(net(x.flip(1)), active.flip(1), atol=1e-5),
                        "Order-sensitive slate scoring",
                    )
                if task.family == "gr":
                    _require(
                        torch.allclose(
                            active.exp().sum(1), torch.ones(len(x)), atol=1e-5
                        ),
                        "Unnormalized retrieval",
                    )
                if task.family == "sets":
                    _require(
                        torch.allclose(net(x.flip(1)), active, atol=1e-5),
                        "Order-sensitive set prediction",
                    )
                    _require(
                        net(torch.cat([x, x[:, :1]], 1)).shape == base.shape,
                        "Fixed set size",
                    )
                if task.family == "vision" and x.size(1) == 2:
                    visible = x[:, 1].flatten(1).bool()
                    _require(
                        torch.equal(active[visible], base[visible]),
                        "Overwrote visible pixels",
                    )
            return {
                "parameters": params,
                "buffers": buffers,
                "shape": list(out.shape[1:]),
                "max_probe_change": (active - base).abs().max().item(),
            }
    except (RuntimeError, TypeError, SyntaxError, AttributeError, IndexError) as error:
        raise ValueError(f"Model probe failed: {error}") from error


def _state(run, names, tried, *, diagnostics=False):
    """Make a validation-only participant view. Never serialize T1 or evaluator data."""
    trials = run["trials"]
    task, stalls, prior = observations(run, len(trials))
    leader = study.best_trial(task, trials)
    released = [
        {
            "trial": r["trial"],
            "score": r.get("validation", {}).get("score"),
            "source": r["candidate"]["source"],
            "idea": name,
            "hypothesis": r["hypothesis"],
        }
        for r, name in zip(trials[1:], names, strict=True)
    ]
    outcomes = [
        {
            "trial": r["id"],
            "idea": t["idea"],
            "compared_with": r["reference"],
            "outcome": r["outcome"],
            "gains": r["gains"],
        }
        for t, r in zip(released[1:], prior, strict=True)
    ]
    # Orient both measurements against today's leader. A small gain can
    # change that leader without reaching the practical improvement threshold.
    direction = 1 if task.metric == "ndcg@10" else -1
    for row, trial in zip(outcomes, trials[2:], strict=True):
        row["gains_vs_current_leader"] = [
            direction * (fit["score"] - reference["score"])
            for fit, reference in zip(
                trial.get("validation", {}).get("fits", []),
                leader["validation"]["fits"],
            )
        ]
    state = {
        "through": len(trials),
        "family": task.family,
        "problem": task.problem,
        "metric": task.metric,
        "steps": task.steps,
        "max_elements": engine.MAX_PARAMETERS,
        "input": list(engine.public_data(task.id, "train")[0].shape[1:]),
        "stalls": stalls,
        "observations": outcomes,
        "leader": released[leader["trial"] - 2],
        "minimum_gain": challenge.margin(task.metric, leader["validation"]["score"]),
        "tried": list(tried),
        "programs": [agent.program_key(t["source"]) for t in released],
    }
    if diagnostics:
        validation = leader["validation"]
        state["leader_seed_spread"] = abs(
            validation["fits"][1]["score"] - validation["fits"][0]["score"]
        )
        state["fit_history"] = [
            {
                "trial": row["trial"],
                "parameters": row["validation"]["parameters"],
                "loss_traces": [fit["loss"] for fit in row["validation"]["fits"]],
            }
            for row in trials[1:]
            if "validation" in row
        ]
    return state, released


def ada_pair(task_id, released):
    """Adapt the bundled trusted Ada policy. Reserve two slots before fitting either."""
    _, family, slug = task_id.split(".")
    task = {"family": family, "slug": slug, "metric": engine.TASKS[task_id].metric}
    prior = [{}] + [{"validation": {"score": t["score"]}} for t in released]
    drafts = []
    for _ in range(2):
        source, hypothesis = ada_invent.propose(None, task, prior)
        drafts.append({"source": source, "hypothesis": hypothesis, "idea": hypothesis})
        prior.append({})  # Budget position only. No invented score for the lead.
    return drafts


def run(
    task_id,
    *,
    policy="5",
    memory,
    decide,
    draft=ada_pair,
    specialize=True,
    tournament=True,
    reviewed_blocks=(),
):
    """Run six edits and lock by validation. Only use operator-reviewed draft code."""
    task = engine.TASKS[task_id]
    _require(task.suite == "discovery", "Requires a Hard Discovery task")
    if policy in ("5", agent.GROUNDED_OPEN):
        _require(task_id in burst_tasks(), "Outside the five-family evaluation")
    session = challenge.start(task)
    names, tried, audit = ["incumbent"], [], []
    transfer = policy == agent.TRANSFER
    if transfer:
        from .transfer_blocks import reviewer
        from .transfer_blocks.selection import shortlist

    reserved = policy in (agent.PROTECTED, agent.STABLE, agent.TRANSFER)
    bank = None
    while len(session["trials"]) < engine.BUDGET:
        state, released = _state(
            session,
            names,
            tried,
            diagnostics=(policy == "5" and specialize and tournament)
            or (
                (reserved or policy in (agent.GROUNDED_OPEN, agent.RANKED_OPEN))
                and len(session["trials"]) == 2
            ),
        )
        drafts = draft(task_id, deepcopy(released))
        if reserved and state["through"] == 2:
            bank = reserve.prepare(
                state,
                drafts,
                blocks=reviewed_blocks,
                stable=policy in (agent.STABLE, agent.TRANSFER),
                memory=memory,
                decide=decide,
                check=partial(probe, task),
            )
            pair, decision = tuple(drafts), bank.trace
        elif reserved and state["through"] == 6:
            pair, decision = reserve.select(
                bank,
                state,
                drafts,
                decide=reviewer(task_id, decide) if transfer else decide,
                profile=partial(reserve.initialization_profile, task),
            )
        else:
            pair, decision = agent.propose_pair(
                state,
                drafts,
                policy="1" if reserved else policy,
                memory=memory,
                decide=decide,
                check=partial(probe, task),
                specialize=specialize,
                tournament=tournament,
            )
        decision["drafts"] = drafts
        audit.append(decision)
        if decision["action"] == "replace":
            tried.append(decision["card"])
        for proposal in pair:
            study.attempt(
                session, {"source": proposal["source"]}, proposal["hypothesis"]
            )
            names.append(proposal["idea"])
    challenge.check(session, require_edit=True)
    if transfer:
        decision = shortlist(task, session["trials"])
        audit[-1]["validation_selection"] = decision
        study.lock(session, pick=decision["selected"])
    else:
        study.lock(session)
    study.check_lock(session)
    return {"run": session, "decisions": audit}


def check_all():
    """Exercise every supported branch on every public incumbent. No score lookup."""
    tested = 0
    for task in engine.TASKS.values():
        if task.suite != "discovery":
            continue
        parent = challenge.start(task)["trials"][1]["candidate"]["source"]
        shape = tuple(engine.public_data(task.id, "train")[0].shape[1:])
        cards = corrections.supported(task.family, shape)
        _require(bool(cards), f"No supported implementation for {task.id}")
        for card in cards:
            probe(task, agent.compose(parent, task.family, shape, card))
            tested += 1
    return tested


def check_specialists():
    """Probe each block, head and attachment on one incumbent per schema."""
    tested = 0
    seen = set()
    for task_id in burst_tasks():
        task = engine.TASKS[task_id]
        shape = tuple(engine.public_data(task.id, "train")[0].shape[1:])
        schema = (task.family, shape)
        if schema in seen:
            continue
        seen.add(schema)
        parent = challenge.start(task)["trials"][1]["candidate"]["source"]
        menu = specialists.FAMILIES[task.family].MENU
        _require(
            set(menu) == set(corrections.supported(*schema)), "Unmatched evidence menu"
        )
        for card, blocks in menu.items():
            for block in blocks:
                for head in ("linear", "nonlinear"):
                    for mode in ("direct", "residual"):
                        plan = {
                            "card": card,
                            "block": block,
                            "head": head,
                            "mode": mode,
                        }
                        probe(task, specialists.compose(parent, *schema, plan))
                        tested += 1
    return tested


def demo():
    """Scripted ranking example. Exercise a veto without a model request."""

    def reader(packet):
        if "directory" in packet:
            return {"q": ["deepsets"]}
        note = packet["cases"]["q"]["evidence"]["deepsets"]
        return {
            "q": {"use": ["deepsets"], "answer": note["idea"], "check": note["check"]}
        }

    def decide(packet):
        if packet["stage"] == "adapt":
            if packet["state"]["through"] != 4:
                return {}
            return {
                "card": "deepsets",
                "block": "center",
                "head": "nonlinear",
                "mode": "residual",
                "anchor": packet["comparison"]["anchor_trials"][0],
                "target": "fixed_lead",
                "intent": "complement",
                "change": "Test the largest coordinate deviation alongside the total absolute deviation used by the lead.",
                "gap": "Two items at the same Manhattan distance may differ along one extreme coordinate.",
                "prediction": "Penalizing extreme deviations may improve centrality ranking.",
                "failure": "the correction misses the NDCG improvement target.",
                "leader_edge": "The leader uses overall distance and can miss a single extreme deviation.",
                "transfer_risk": "Shared row weights preserve order invariance but may still fit nuisance coordinates.",
                "displaced_value": "The independent backup tests a different distance statistic.",
            }
        if packet["stage"] == "filter":
            return {
                "residual": {
                    "task_fit": True,
                    "plan_fit": True,
                    "mechanism_fit": True,
                    "reason": "For slate centrality, the maximum deviation from the pooled mean complements the lead's total Manhattan distance.",
                }
            }
        return {
            "choice": "keep",
            "reason": "Preserve the independent test of centrality.",
            "leader": {
                "pass": False,
                "reason": "The existing slate features already describe centrality.",
            },
            "transfer": {
                "pass": False,
                "reason": "Row symmetry does not rule out coordinate shortcuts.",
            },
            "opportunity": {
                "pass": False,
                "reason": "A distinct distance statistic gives a cheaper test of the gap.",
            },
        }

    return run(
        "discovery.dnn.catalog-center",
        memory=ResearchMemory(DATA, reader),
        tournament=False,
        decide=decide,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--list-burst", action="store_true", help="List the default thread-burst cohort"
    )
    mode.add_argument(
        "--check-specialists",
        action="store_true",
        help="Probe each task-specific composition",
    )
    mode.add_argument(
        "--check-all",
        action="store_true",
        help="Probe all supported corrections without fitting",
    )
    mode.add_argument(
        "--demo",
        type=Path,
        metavar="FILE",
        help="Train the scripted example and write a new JSON file",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.list_burst:
        print("\n".join(burst_tasks()))
    elif args.check_specialists:
        print("Passed", check_specialists(), "task-specific composition checks")
    elif args.check_all:
        print("Passed", check_all(), "task and correction checks")
    else:
        if args.demo.exists():
            parser.error("Choose a new output file")
        result = demo()
        with args.demo.open("x") as fp:
            json.dump(result, fp, indent=2, allow_nan=False)
        print("Decisions", [d["action"] for d in result["decisions"]])
        print("Validation lock", result["run"]["lock"])
