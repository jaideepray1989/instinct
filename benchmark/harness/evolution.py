"""Fit one reusable prompt and tool policy with the upstream GEPA optimizer."""

import logging

# Each proposal costs one matched pair of train batches. A strict improvement
# also needs a complete evaluation on the development tasks.
BATCH = 2


class _Adapter:
    propose_new_texts = None  # GEPA calls the custom candidate proposer below.

    def __init__(self, evaluate, budget):
        self.run = evaluate
        self.budget = budget
        self.calls = 0

    def evaluate(self, batch, candidate, capture_traces=False):
        from gepa import EvaluationBatch

        if self.calls + len(batch) > self.budget:
            raise RuntimeError("GEPA evaluation would exceed the rollout budget")
        rows = []
        for task_id in batch:
            self.calls += 1
            score, trace = self.run(task_id, candidate.copy())
            if not 0 <= score <= 1:
                raise ValueError("Expected a normalized harness score")
            rows.append({"task_id": task_id, "score": float(score), "trace": trace})
        return EvaluationBatch(
            outputs=[r["trace"] for r in rows],
            scores=[r["score"] for r in rows],
            trajectories=rows if capture_traces else None,
        )

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        return {field: eval_batch.trajectories for field in components_to_update}

    @staticmethod
    def log(message):
        logging.getLogger(__name__).debug(message)


def optimize(
    train: list[str],
    dev: list[str],
    initial: dict[str, str],
    evaluate,
    reflect,
    budget: int,
    seed: int,
) -> tuple[dict[str, str], dict]:
    """Score train/dev only. Return GEPA's best dev harness and its cost curve.

    evaluate(task_id, harness) returns a score in [0, 1] and a public trace.
    reflect(parent, field, examples) returns replacement text for one field.
    GEPA sees per-task dev scores for Pareto selection. The editor receives
    only the selected parent's train minibatch.
    """
    import gepa

    if len(train) < BATCH or not dev or budget < len(dev):
        raise ValueError("Need two train tasks, a dev set and budget for seed scoring")
    if len(set(train + dev)) != len(train) + len(dev):
        raise ValueError("GEPA requires distinct, disjoint train and dev IDs")
    if set(initial) != {"prompt", "tools"}:
        raise ValueError("GEPA expects a prompt and a tool policy")

    adapter = _Adapter(evaluate, budget)
    curve = []

    def stop(state):
        # GEPA normally checks its budget between iterations. Reserve even the
        # conditional dev pass up front so that accepting a proposal always fits.
        curve.append(
            {
                "calls": adapter.calls,
                "best_score": max(state.program_full_scores_val_set),
            }
        )
        return adapter.calls + 2 * BATCH + len(dev) > budget

    def propose(candidate, reflective_dataset, components_to_update):
        (field,) = components_to_update
        text = reflect(candidate.copy(), field, reflective_dataset[field])
        return {field: text}

    result = gepa.optimize(
        seed_candidate={"prompt": initial["prompt"], "tools": initial["tools"]},
        trainset=train,
        valset=dev,
        adapter=adapter,
        custom_candidate_proposer=propose,
        candidate_selection_strategy="pareto",
        module_selector="round_robin",
        reflection_minibatch_size=BATCH,
        acceptance_criterion="strict_improvement",
        skip_perfect_score=False,
        use_merge=False,
        cache_evaluation=False,
        track_best_outputs=False,
        stop_callbacks=stop,
        logger=adapter,
        seed=seed,
    )
    iterations = len(curve) - 1
    expected = 2 * BATCH * iterations + result.num_candidates * len(dev)
    if adapter.calls != result.total_metric_calls or adapter.calls != expected:
        raise RuntimeError("Incomplete GEPA proposal or inconsistent rollout count")
    return result.best_candidate, {
        "calls": adapter.calls,
        "best_score": result.val_aggregate_scores[result.best_idx],
        "candidates": result.num_candidates,
        "iterations": iterations,
        "curve": curve,
    }
