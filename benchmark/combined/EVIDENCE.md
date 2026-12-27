# Evidence-gated ranking

A researcher submits an independent draft. A plateau opens a review. The reviewer may leave the draft alone or introduce one alternative. The evidence needed depends on the slot.

| Decision | Required evidence | Result |
|---|---|---|
| Keep the draft | No stall, no suitable challenger, or insufficient support for promotion | Keep the original order |
| Test a different hypothesis | An explanation of which uncertainty the challenger addresses better than a secondary candidate | Replace one slot below first |
| Promote a challenger | A comparable measured regression for the lead's mechanism or a comparable measured win for the challenger | Move the original lead to second and drop the last candidate |
| Disqualify the lead | A specific hard requirement in the task that the lead violates | Replace the first slot directly |

**What counts as measured evidence?** Cite a local validation comparison or at least two distinct donor tasks for the same claim. Every cited comparison for that claim needs at least two paired seeds with the same direction and a mean effect at least as large as its own practical margin. The [packet builder](evidence.py) only offers released data. The [ranking function](../../modelgrove/memory/evidence.py) checks the cited numbers and task IDs. Papers can motivate a hypothesis. A paper or a tag match alone cannot promote it.

**What remains a judgment?** A reviewer must check the mechanism and its direction, bottleneck, metric, resources and expected advantage over the original choice. Include contrary results when assessing a claim. The code verifies the presence of an explanation and checks that a quoted constraint occurs in the supplied question. It cannot establish whether the explanation is sound, two programs are different in substance or a proposal really violates a quoted requirement. Preserve the packet, review and order for audit.

## Try a decision

This example uses illustrative values. The core requires only Python. Run it in the repository root.

```python
from modelgrove.memory.evidence import Challenge, rank

packet = {
    "task": "sparse-events",
    "question": "Predict the severity of rare events within a window.",
    "draft": ["Average all event embeddings", "Attend to the last event"],
    "trigger": True,
    "observations": {
        "T3": {"dataset": "sparse-events", "gains": [-0.041, -0.037], "minimum": 0.03}
    },
}
review = Challenge(
    option="M1",
    slot=1,
    reason="T3 diluted rare spikes with the same mean pooling. Max pooling preserves their magnitude.",
    against=("T3",),
)
print(rank(packet, ["Max pool event embeddings"], review=review))
# {'order': ['M1', 'P1'], 'basis': 'measured'}
```

Entries beginning with P identify independent candidates, with M identifying memory candidates. Both use one-based indices. An unsuccessful promotion leaves every slot unchanged. A reviewer can explicitly choose to test a mechanism in a lower slot instead.

## Inspect a real review packet

With the [CPU dependencies](../autoresearch/requirements.txt), run these commands from the repository root.

```sh
python -m benchmark.combined.rank --demo discovery.dnn.compatibility > review.json
python -m benchmark.combined.rank < review.json
```

The demo uses the first pair in the public Discovery archive for earlier feedback. It takes independent ideas C and D as the next draft and reviewed idea F as an available challenger. It never fits the proposals. The default null review abstains. In a copy of the file, change the top-level `review` field to the following object and rerun the second command to substitute F in the second slot.

```json
{
  "option": "M1",
  "slot": 2,
  "reason": "The explicit diagonal branch preserves signed preference matches while the outer-product network tests off-axis interactions."
}
```

For a lead challenge supply `slot` 1 and either `against` or `support` as a list of packet observation IDs, or `violation` as an exact quote. Generate and retain the packet on the evaluator side. In a blind run, only the review and alternative hypotheses should come from the reviewer. The CLI trusts the supplied packet.

## Wire it into a run

Install the [CPU benchmark dependencies](../autoresearch/requirements.txt). Run from the repository root so Combined Reflection can resolve its paper graphs.

```python
from benchmark.combined.evidence import discovery, plan
from modelgrove.memory.evidence import rank


def review_if_needed(packet, reviewer):
    if not packet["trigger"]:
        return rank(packet)
    # The callback gets no new outcomes and returns texts and a Challenge or None.
    options, challenge = reviewer(packet)
    return rank(packet, options, review=challenge)


def choose_pair(session, through, hypotheses, ledger, checkpoint, prior, reviewer):
    packet = discovery(
        session, through=through, draft=hypotheses,
        memory=ledger, study_name="online", as_of=checkpoint, prior=prior,
    )
    return review_if_needed(packet, reviewer)


def choose_plan(task, family, question, ideas, track, earlier_hits, reviewer):
    packet = plan(
        task=task, family=family, question=question, draft=ideas,
        track=track, outcomes=earlier_hits,
    )
    return review_if_needed(packet, reviewer)
```

### Hard Discovery

Use the independent first pair after the fixed starter and incumbent. Before pair two or three, pass the released session prefix through trial 4 or 6. A pair stalls when the validation leader improves less than 3% on NLL or RMSE, or less than 0.005 on NDCG@10, relative to the leader entering that pair. Pass prior paper offers as axis and value pairs. Use the [validation ledger](EXPERIENCE.md) synchronized at each round boundary, separated by policy. Exclude the target and declared exposures from donor retrieval.

The gate ranks the next two experiments. It never overrides the validation leader or issues additional fits. Run exactly the two shortlisted programs, release their validation feedback, then draft the next pair. After six edits, lock the best eligible validation trial for [hidden scoring](../autoresearch/SCORING.md#hard-discovery). For pairs, moving a challenger to first and retaining the lead tests the same two proposals as replacing slot two.

### Research plans

Use five distinct independent proposals. Track prior first-choice hits as booleans in chronological order, separately for each policy and case family. Two consecutive misses in that family trigger review. A hit resets the streak. Record only outcomes available before the next decision. A miss means no match to a documented winner and does not establish an experimental regression.

For quality analogies, pass an earlier frozen validation ledger through `memory`, `study_name` and `as_of` to `plan`. Use the mapped donor architecture family for retrieval. Performance questions omit quality comparisons. The caller supplies any precomputed paper-assisted candidates to the reviewer. When feedback is unavailable, keep the independent ranking.
