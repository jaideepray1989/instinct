"""Select trainable operators by reflected mechanism and public tensor layout."""

from copy import deepcopy
from functools import partial

from .. import reserve
from ..early_blocks import gains
from . import dnn, fallback
from .pins import PINS


def implementations(family, shape):
    """Only the input contract is known here. The task ID never selects code."""
    if (family, tuple(shape)) == ("dnn", (16, 8)):
        from .dnn import BLOCKS
    elif (family, tuple(shape)) == ("gr", (12, 20)):
        from .gr import BLOCKS
    else:
        raise ValueError("Unsupported slate or retrieval interface")
    return BLOCKS


def probe(task, source):
    """Reject constant shifts and order shortcuts on unlabeled training inputs."""
    import torch

    from benchmark.autoresearch import engine

    from ..agent_run import probe as interfaces

    result = interfaces(task, source)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(712)
        x = engine.public_data(task.id, "train")[0][:8].clone()
        model = engine.build(task, {"source": source}).eval()
        if sum(engine.size(model)) > engine.MAX_PARAMETERS:
            raise ValueError("Implementation exceeds the element budget")
        # A logit shift shared across all alternatives can have nonzero
        # gradients but cannot change any ordering or class probability.
        branch = model.correction
        raw = branch(x)
        contrast = raw - raw.mean(-1, keepdim=True)
        direction = torch.randn_like(contrast)
        weights = branch.readout.weight
        (grad,) = torch.autograd.grad((direction * contrast).mean(), weights)
        if not torch.isfinite(grad).all() or grad.abs().max().item() <= 1e-7:
            raise ValueError("No usable gradient for relative item scores")
        with torch.no_grad():
            weights.normal_(0, 0.1)
            active = branch(x)
            if task.family == "dnn":
                order = torch.randperm(x.shape[1])
                actual = branch(x[:, order])
                target = active[:, order]
            else:
                # The incumbent may learn identities. Check only the mechanism
                # under independent group and slot renaming, with its gate open.
                a, b = torch.randperm(8), torch.randperm(8)
                groups, slots, rest = x.split((8, 8, 4), -1)
                actual = branch(torch.cat((groups[..., a], slots[..., b], rest), -1))
                target = active.reshape(-1, 8, 8)[:, a][:, :, b].flatten(1)
            if not torch.allclose(actual, target, atol=1e-5, rtol=1e-5):
                raise ValueError("Branch failed the active permutation check")
            result["contrast_gradient"] = grad.abs().max().item()
            result["permutation_error"] = (actual - target).abs().max().item()
    return result


def prepare(
    task,
    state,
    drafts,
    *,
    memory,
    decide,
    independent=None,
    cross_initializers=False,
    rescue=False,
):
    """Restrict code to both the verified paper and the exact reflected record."""
    if task.family != state["family"] or state["metric"] != "ndcg@10":
        raise ValueError("Mismatched ranking interface")
    bank = reserve.prepare(
        state,
        drafts,
        blocks=implementations(task.family, state["input"]),
        memory=memory,
        decide=decide,
        check=partial(probe, task),
        record_hashes=PINS,
        rescue=rescue,
        initializers=dnn.CROSS_INITIALIZERS
        if cross_initializers and task.family == "dnn"
        else None,
    )
    if rescue:
        return bank
    return fallback.offer(
        bank, state, drafts, independent, decide, partial(probe, task)
    )


def retire(bank, record, leader, challenger):
    """Skip the other attachment on seed disagreement against the prior leader."""
    # A timeout consumes the slot. There is no paired measurement to
    # justify a second attachment, and it is not a measured regression.
    timeout = challenger.get("error", "").startswith("TimeoutError:")
    paired = [] if timeout else gains(leader, challenger)
    retired = timeout or min(paired) <= 0
    if retired:
        bank.candidates = {
            key: cand
            for key, cand in bank.candidates.items()
            if cand["plan"]["block"] != record
        }
    return {
        "record": record,
        "leader": leader["trial"],
        "paired_gains": paired,
        "retired": retired,
        **({"reason": "timeout"} if timeout else {}),
    }


def run(
    task_id,
    *,
    memory,
    draft,
    decide,
    independent=None,
    cross_initializers=False,
    rescue_only=False,
):
    """Use trusted local draft and independent code. No extra fits or private feedback."""
    from benchmark.autoresearch import challenge, engine, study

    from .. import agent_run

    if rescue_only and not callable(independent):
        raise ValueError("Rescue requires a trusted independent author")
    task = engine.TASKS[task_id]
    if task.suite != "discovery" or task.family not in ("dnn", "gr"):
        raise ValueError("Expected DNN or GR Hard Discovery")
    session = challenge.start(task)
    names, decisions = ["incumbent"], []
    for turn in range(3):
        # The card list would reveal which proposals came from memory.
        # Keep it in the trace. Older packets still contain prior idea names.
        state, released = agent_run._state(session, names, [], diagnostics=turn == 0)
        drafts = tuple(draft(task_id, deepcopy(released)))
        if len(drafts) != 2:
            raise ValueError("Expected a pair of independent drafts")
        if turn == 0 and rescue_only:
            trace = {"through": 2, "phase": "opening", "action": "keep", "leader": 2}
            bank = reserve.Bank(state["problem"], state["programs"][0], {}, trace)
            fallback.offer(
                bank, state, drafts, independent, decide, partial(probe, task)
            )
            pair = drafts
        elif turn == 0:
            bank = prepare(
                task,
                state,
                drafts,
                memory=memory,
                decide=decide,
                independent=independent,
                cross_initializers=cross_initializers,
            )
            pair, trace = drafts, bank.trace
        else:
            rescue = None
            if (
                turn == 2
                and rescue_only
                and not any(reserve.available(bank, state, drafts))
            ):
                bank = prepare(
                    task,
                    state,
                    drafts,
                    memory=memory,
                    decide=decide,
                    cross_initializers=cross_initializers,
                    rescue=True,
                )
                rescue = bank.trace
            pair, trace = reserve.select(
                bank, state, drafts, decide=decide, middle=turn == 1, require_clear=True
            )
            if rescue is not None:
                trace["rescue"] = rescue
        leader = study.best_trial(task, session["trials"])
        trace["drafts"] = list(drafts)
        decisions.append(trace)
        for proposal in pair:
            trial = study.attempt(
                session, {"source": proposal["source"]}, proposal["hypothesis"]
            )
            if not trial.get("eligible"):
                error = trial.get("error", "")
                if not error.startswith("TimeoutError:"):
                    raise ValueError(f"Ineligible trial {trial['trial']}: {error}")
                trace.setdefault("timeouts", []).append(trial["trial"])
            # Avoid explicit origin labels like "independent.direct" in a
            # rescue question or vote. Source style can still reveal the author.
            names.append(
                proposal["hypothesis"]
                if rescue_only and "grounding" in proposal
                else proposal["idea"]
            )
        if turn == 1 and trace["action"] == "replace":
            trace["follow_up"] = retire(bank, trace["plan"]["block"], leader, trial)
    challenge.check(session, require_edit=True)
    study.lock(session)
    study.check_lock(session)
    return {"run": session, "decisions": decisions}
