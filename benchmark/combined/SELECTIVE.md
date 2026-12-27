# Selective memory for architecture research

Two policies decide when to consult [Combined Reflection](README.md) and the [experiment ledger](EXPERIENCE.md). Both start with an independent draft. The researcher owns the final choice. The scorer, candidate budget and validation leader rule stay the same.

| Decision | Selective | Full selective |
|---|---|---|
| Before each experiment | Check for a previous failure. Change the proposal or justify a retry. | Same |
| One stalled Discovery pair | Diagnose a weak assumption using earlier results, paper guidance and relevant comparisons. | Same |
| Two consecutive stalled pairs | Diagnose again with the updated evidence. | Try at least one direction outside the four previous edits. |
| Progress resumes | Return to checking drafts. | Return to checking drafts. |

## Run a review

Use the [CPU dependencies](../autoresearch/requirements.txt) and run from the repository root.

```bash
python -m benchmark.combined.selective --policy selective --task discovery.dnn.compatibility
python -m benchmark.combined.selective --policy full --task discovery.dnn.compatibility
```

The example loads the archived first pair on all 50 tasks. The two commands yield the same decision because only one pair has run. The output includes the two seed gains for each edit, the paper references and any retrieved analogies. A positive gain always favors the new edit over the reference.

### Discovery

Call the [Discovery adapter](selective.py) before each pair. Supply a session prefix through trial 2, 4 or 6. The first two trials are the fixed starter and incumbent. The next six experiment slots belong to the researcher.

```python
from benchmark.combined.selective import discovery, check_drafts, submit_pair


def prepare(run, through, ledger, checkpoint, policy, earlier_offers):
    return discovery(
        run, through=through, policy=policy, memory=ledger,
        experience_study="architecture-search", as_of=checkpoint,
        prior=earlier_offers,
    )


def check_before_training(packet, hypotheses, justification=""):
    alerts = check_drafts(packet, hypotheses)
    if any(alerts) and not justification:
        return {"revise_or_explain": alerts}
    return submit_pair(packet, hypotheses, retest=justification)
```

* Ingest each completed pair with [the validation adapter](../autoresearch/experience.py). Pin the ledger at the same round boundary for every task. Use a separate ledger for each independent arm after they diverge. Keep the earlier snapshot IDs. Supply the previously offered axis and value pairs as `earlier_offers`.
* Start with `through=2` and empty histories. In screen mode the operator can check the independent draft privately. Show the researcher warnings only when a proposed edit resembles an earlier failure. A choice with an unresolved warning cannot pass `submit_pair`. The code checks for an explanation of at least 15 characters. The operator still has to review its substance.
* A pair stalls when the best eligible model reduces NLL or RMSE by less than 3% or improves NDCG@10 by less than 0.005 against the leader entering that pair. Check the threshold afresh at every boundary.
* In diagnosis mode ask which assumption the failed experiment challenges. Review the original paper suggestions and at most one regression and one win matched to the unsuccessful edits. In exploration mode ask for a different representation, architectural component or inductive bias. The retriever looks for a prior win with a nonempty set of tags disjoint from all previous edits. When no example qualifies, the agent must invent the alternative. The researcher decides whether a change is substantively new. A tag alone cannot prove novelty.
* Check the final hypotheses again before training. Archive the warnings, any justification, the actual candidate code and the measured results. Neither policy gets extra fits. After trial 8, record the last pair for future use and lock the validation leader.

The [matching rules](../../modelgrove/memory/selective.py) use coarse mechanism tags derived from hypothesis text. Two descriptions match if they share a tag, or share at least two retained words and have a Jaccard similarity of at least 0.2. A local warning requires an invalid fit or a regression on both seeds. A tie or an inconsistent pair alone does not count as a failure. Different edits can share a tag and an ablation can reverse its meaning. Explain the changed conditions before retrying.

### Research plans

One-shot prompts provide no training trajectory. Use an offline replay or an environment that returns outcomes before the next decision. For each policy, keep a separate history of actual top-choice hits per case family.

| Earlier consecutive misses in that family | Selective | Full selective |
|---:|---|---|
| 0 or 1 | Screen the plain draft and request review only on a warning | Same |
| 2 | Diagnose and revise the plateau draft | Same |
| 3 or more | Diagnose and revise | Diagnose and include a new intervention in the five ranked ideas |

```python
from benchmark.combined.selective import plan_review
from modelgrove.memory.selective import lessons


def review_plan(db, checkpoint, task, family, prompt, drafts, previous_hits, policy):
    peers = lessons(
        db, dataset=task, model=family, study="prior-max", as_of=checkpoint,
    )
    return plan_review(
        drafts, outcomes=previous_hits, policy=policy, question=prompt, peers=peers,
    )
```

The two keys of `drafts` are `plain` and `plateau`. Each list has five ordered interventions. Supply only earlier booleans to `previous_hits`, oldest first. Append the new hit after choosing and scoring a plan. The first hit ends the streak. For performance plans use `peers=[]` when the ledger contains only model-quality evidence. A family miss is a routing signal. It says nothing about whether an unmatched proposal would fail if trained.

For each tag the operator averages validation votes within a donor task. Wins contribute +1, regressions −1 and mixed results zero. A draft warning requires at least two net-negative donor tasks and more negative than positive tasks. The plan researcher can preserve a justified ranking, reorder it or introduce a new intervention. Screen new interventions as well. The target and declared exposures are excluded from donor retrieval. Use explicit task IDs and curate exposure metadata because related tasks may share data.

For a compact revision log, use `finalize_plan(decision, ranking, reason=..., alternative=...)`. Digits name the original positions. For example, `"1N234"` keeps the first draft on top, inserts the alternative second and drops the fifth draft. The function rejects a changed independent plan, an unexplained intervention, duplicate positions and a full exploration without a new intervention. It can check text equality. The researcher must still check the mechanism and feasibility of the change.
