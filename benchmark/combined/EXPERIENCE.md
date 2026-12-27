# Learning from architecture experiments

A review can now retrieve **what actually happened to an earlier edit**, including cases where a similar edit hurt. Instinct stores validation observations in the existing [SQLite experiment ledger](../../MEMORY.md). After each batch, the next review updates which examples it retrieves and how much support a mechanism has across tasks. The language model weights and [30-paper arXiv library](../paper_memory/PAPERS.md) stay fixed.

## Inspect a real decision

Run from the checkout with the [CPU dependencies](../autoresearch/requirements.txt) installed.

```bash
python -m benchmark.combined.discovery --db .grove/experience.db --task discovery.dnn.compatibility
python -m modelgrove memory --db .grove/experience.db show discovery-independent/discovery.dnn.scarcity/209/T3
```

This demo reads the first two edits and their controls from the 50 archived [independent sessions](../autoresearch/results/discovery-hard/sessions.jsonl). It reads no refits and runs no submitted models. For `compatibility` the first pair stalls. The review offers two papers and summarizes twelve changes from six other DNN tasks. Three changes won, three regressed and six had mixed or small effects. One edit pooled attribute margins on `scarcity`. NDCG declined by 0.00148 and 0.00659 on the two validation seeds. That observation suggests checking whether the new task needs the absolute feature values.

## Update memory after training

Use a separate study and database for each independent experiment. The operator holds the ledger. Researchers get only the returned packet. This function takes the active sessions after all tasks finish the same pair of edits.

```python
from benchmark.autoresearch.experience import records
from benchmark.combined.discovery import review
from modelgrove import ExperimentMemory


def finish_pair(sessions, through, prior):
    name = "architecture-search"
    with ExperimentMemory(".grove/search.db") as db:
        receipt = db.ingest(
            trial
            for run in sessions
            for trial in records(run, study_name=name, through=through)
        )
        checkpoint = receipt["snapshot"]
        if through == 8:
            return checkpoint, {}
        packets = {}
        for run in sessions:
            key = run["task"]
            packet = review(
                run, through=through, memory=db, experience_study=name,
                as_of=checkpoint, prior=prior.get(key, ()),
            )
            if packet:
                packets[key] = packet
                prior.setdefault(key, set()).update(
                    (c["axis"], c["value"]) for c in packet["candidates"]
                )
        return checkpoint, packets
```

Call with `through=4`, then `6`, then `8`. Trials 1 and 2 are the starter and strong incumbent. Each subsequent pair shares the leader entering that pair as its reference. Replaying an unchanged prefix is idempotent. Conflicting records fail the entire transaction. Keep each snapshot ID for later replay. Never use a later snapshot to reconstruct an earlier decision.

A review fires only if the latest pair reduced NLL or RMSE by less than 3%, or improved NDCG@10 by less than 0.005. The operator checks again at the next boundary. There is no review before the first pair or after the final one. On a stall, `review` still returns the original paper suggestions when called without the ledger arguments. A repeated suggestion is deprioritized when unused alternatives exist.

The [Discovery adapter](../autoresearch/experience.py) reads a bounded prefix of operator-validated sessions. It checks fit means, validation seeds and comparisons. Each stored observation links to the earlier reference on the same seed. The ledger includes the hypothesis, source digest, size, fitting cost and a short task description. No final selection, private workload, test score or proposal label is part of the record. The operator remains responsible for validating source provenance and keeping untrusted text or answers out of the hypotheses.

## How evidence changes the review

| Observed result | Treatment |
|---|---|
| Every seed improved and mean gain reached the required margin | Win, vote +1 |
| Every seed worsened | Regression, vote −1 |
| Small positive effects, ties or disagreement | Mixed, vote 0 |
| Fewer than two distinct seeds, duplicate seeds or a failed fit | Count separately and omit from support |

Only the requested study and model family contribute. The [retriever](../../modelgrove/memory/experience.py) excludes the target task and records declaring exposure to it. Use canonical IDs and record related datasets in `exposure` when applicable. Related tasks can still share a corpus. This filter alone cannot establish independence across corpora.

The adapter assigns coarse tags such as pooling and attention from the hypothesis text. For each tag, average votes within each task. Sum those averages and divide by the number of contributing tasks plus two, shrinking sparse evidence toward zero. This prevents a large search on a single dataset from dominating. For each outcome, rank by normalized BM25 relevance to the question and context. Add one quarter of the mean tag support for wins, subtract it for regressions. Retrieve at most one win and one regression, filling a gap with a mixed result when available. Relevance can be weak even within one family. Read the source tasks and seed gains before acting. The tags describe bundles of changes and can include ablations. They cannot identify a causal effect or predict runtime from a quality metric.

For your own tasks, call `db.experience(question, dataset=target, model=family, study=name, as_of=snapshot)` directly or pass `memory=db, experience_study=name, as_of=snapshot` to [Combined Reflection](../../REFLECT.md#combined-reflection). Set `Trial.config["minimum"]` to the practical gain in the metric's own units. It defaults to zero outside Discovery. Set identical `patterns` and configurations across seeds. Changes to the evidence or snapshot change the packet ID and invalidate stale decisions.
