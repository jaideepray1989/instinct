"""A validation-only agent read, experiment and write cycle. No model dependencies."""

from modelgrove import ExperimentMemory


def run_trial(
    memory, fit, *, context, trial_id, step, change, baseline=None, sources=()
):
    """fit(config, log) calls log(train_loss=..., val=...) each epoch and returns NDCG@10."""
    with memory.track(
        **context,
        id=trial_id,
        step=step,
        baseline=baseline,
        hypothesis=change["hypothesis"],
        config=change["config"],
        patterns=change["patterns"],
        playbooks=change["playbooks"],
        sources=list(sources),
    ) as event:
        score = fit(change["config"], event.log)
        event.finish(score)
    return memory.show(trial_id)


def inspect_history():
    with ExperimentMemory() as history:
        history.seed("tutorial")
        cutoff = history.snapshot()
        rows = history.compare(
            study="tutorial", model="dnn", config={"edit": "no_pop"}, as_of=cutoff
        )
        for row in rows:
            print(
                f"{row['dataset']:6s}  {row['mean_reference']:.5f} -> {row['mean_score']:.5f}"
                f"  gain {row['mean_gain']:+.5f}  {row['outcomes']}"
            )
        matches = history.search(
            "popularity", model="gr", dataset="synthetic-head", as_of=cutoff, k=1
        )
        print(matches[0]["hypothesis"])
        span = matches[0]["implementation"][0]
        print(span["path"], span["first"], span["last"])


if __name__ == "__main__":
    inspect_history()
