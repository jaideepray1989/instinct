# Evidence-gated researcher

This policy uses validation feedback to choose **what to investigate next**. It shares the first pair of experiments with an independent baseline. A researcher then diagnoses the bottleneck and writes four new architecture experiments in two rounds. After each pair, the evaluator updates the evidence available for the next decision.

[Researcher API](researcher.py) · [Ranking policy](EVIDENCE.md) · [Validation ledger](EXPERIENCE.md) · [Hard Discovery scoring](../autoresearch/SCORING.md#hard-discovery)

## Decisions in Hard Discovery

| Signal from the last pair | Next action | External evidence |
|---|---|---|
| The new leader cleared the practical margin and improved on both seeds | Refine the useful mechanism and isolate its contribution | None |
| The new leader cleared the margin on average with inconsistent seed results | Verify the idea using a less sensitive design | None |
| The leader missed the margin for one round | Reconsider the bottleneck and test a competing explanation | Papers and matched validation comparisons |
| Two consecutive rounds missed the margin | Pivot to a different mechanism in at least one slot | Refresh the review and prefer unseen paper suggestions |

Each comparison uses the validation leader **entering** the pair. The minimum improvement is 0.005 NDCG@10 or a 3% reduction in NLL or RMSE. The state reports a separate gap to the original incumbent's practical threshold. A negative gap means the validation target has been cleared.

The researcher can inspect the history, remaining budget, tested mechanism tags and per-trial evidence. The two-seed labels have deliberately narrow meanings.

- **Supported** means both paired gains were positive and the mean cleared the practical margin.
- **Contradicted** means performance regressed on both seeds.
- **Unresolved** covers small gains and mixed evidence.
- **Incomplete** records a failed fit without inferring a regression.

These labels apply to the entire measured change. They cannot identify the cause when multiple components changed together. A tag records a topic mentioned in an earlier hypothesis. It does not establish that every design on that topic has been tested.

### Inspect a decision

Run from the repository root with the [CPU dependencies](../autoresearch/requirements.txt). This reads the public validation archive without executing any submitted model code.

```python
import json
from benchmark.autoresearch.discovery_replay import RESULTS
from benchmark.autoresearch.experience import records
from benchmark.combined.researcher import state
from modelgrove import ExperimentMemory

with (RESULTS / "sessions.jsonl").open() as f:
    runs = [json.loads(line)["independent"] for line in f]

with ExperimentMemory() as ledger:
    checkpoint = ledger.ingest(
        row for run in runs
        for row in records(run, through=4, study_name="example")
    )
    run = next(r for r in runs if r["task"] == "discovery.dnn.compatibility")
    packet = state(
        run, through=4, memory=ledger,
        study_name="example", as_of=checkpoint["snapshot"],
    )
    print(json.dumps(packet, indent=2))
```

Trials 1 and 2 are the starter and incumbent. Pass `through=4` before experiments three and four, then `through=6` before experiments five and six. Use a separate ledger per policy, synchronized across tasks after each round. In the second call, pass the previous offers as `prior=[(o["axis"], o["value"]) for o in packet["offers"]]`. The retrieval query uses the last pair's hypotheses. It excludes the target and known exposures. Record potential overlap in the source metadata.

### Researcher instructions

1. Interpret the latest pair against its entering leader. Cite a trial in that pair. State the assumption it supports or challenges. Identify one remaining uncertainty.
2. Compare candidate experiments by expected gain, applicability of evidence, information gained, novelty and cost. Put the best prospect for robust improvement first. Use the second slot for a discriminating comparison.
3. On a stall, explain which paper insights and donor observations transfer or why the analogy fails. Reserve the first slot for a locally justified choice. An external alternative requires a hard constraint conflict or strong, relevant measurements to displace it. One comparable local comparison or two distinct donor tasks must agree across seeds and clear the corresponding practical margin. Weaker analogies may motivate the second slot.
4. Record the decision with `check_pair(packet, trial=..., diagnosis=..., contrast=..., transfer=...)` before submitting the two programs. Leave transfer empty when external review is off. Preserve both sources and hypotheses, even for unsuccessful trials.
5. Release validation feedback only after the pair is frozen. Recompute the state for the final pair. At the budget limit, lock the best eligible validation trial under the existing scoring rules.

The operator checks state access, trial references and required fields. The researcher assesses relevance and scientific merit. The mode guides generation. It cannot prove that two programs isolate one change, or that a pivot is genuinely new. Each program still consumes a slot. The final architecture selection rule stays fixed.

## One-shot research plans

Research plans have no live experiments. To benchmark diagnosis separately, shuffle the five independent candidate texts without exposing their prior ranks or measured outcomes. Ask the researcher to name the bottleneck and rank those ideas. Map the returned order back to the original indices before passing it to `plan_order`.

Two prior consecutive first-choice misses in the same family permit one external challenge. Use the policy's own past outcomes. A miss indicates a mismatch with the archive and provides no causal evidence. The [ranking gate](EVIDENCE.md) protects the independently diagnosed lead, verifies cited effects or a constraint quote, and limits the change to a single alternative. A reviewer still needs to judge whether the evidence applies.

```python
from benchmark.combined.evidence import plan
from benchmark.combined.researcher import plan_order
from modelgrove.memory.evidence import Challenge

packet = plan(
    task="session-history", family="gr", track="quality",
    question="Predict the next item from a short history.",
    draft=["Widen the head", "Use a GRU", "Tie embeddings",
           "Use a smaller codebook", "Add position embeddings"],
    outcomes=[True, False, False],
)
result = plan_order(
    packet, independent="25134",
    diagnosis="A recurrent history distinguishes sequences with the same item counts.",
    alternatives=["Weight transitions by elapsed time"],
    review=Challenge("M1", 4, "Compare elapsed time with ordinal position."),
)
assert result["order"] == ["P2", "P5", "P1", "M1", "P4"]
```

The example uses illustrative proposals. For a measured study, retain the pre-review order, decision, final ranking, original candidate identities and independent matching labels. Report first-choice and top-five matches separately from Discovery confirmations. This tests how a researcher uses a fixed pool of suggestions. It does not estimate the training performance of a newly invented plan.
