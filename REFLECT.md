# Reflect before changing a model

Use `reflect` to give a coding agent a specific decision. Which piece of evidence applies to this code, and what validation result would change the decision?

In the [paired GPT benchmark](benchmark/incremental/README.md), the Patio expansion displaced all eight retrieved implementation guides and reduced final test NDCG@10 by 4.25%. This API makes the agent review transfer risk before choosing one intervention. The [offline audit](benchmark/reflect/README.md) tests retrieval and feedback. A fresh paired agent experiment is still needed to measure downstream impact.

```mermaid
flowchart TD
    KB["L1 questions, L2 actions and source cards"] --> P["Evidence packet"]
    H["Compatible external trials"] --> P
    L["Named local validation run"] --> P
    P --> A["Coding agent checks local constraints"]
    A --> D{"Checked choice"}
    D -->|Abstain| B["Keep the baseline"]
    D -->|Select| T["Implement and validate one change"]
    T -->|Record attribution| L
```

## Two calls from a coding agent

The following example uses a fresh ledger containing only the 108 Patio validation records. The [catalog coverage](benchmark/incremental/results/input_hashes.json) and [model constraints](benchmark/incremental/TASK.md) come from the Digital Music task. Run from the repository root in Bash.

```bash
python -m modelgrove memory --db .grove/patio-review.db seed --study patio
review_music() {
  python -m modelgrove reflect patio \
    "Can brand affinity or description embeddings improve item ranking?" \
    --memory .grove/patio-review.db --dataset music --model dnn \
    --baseline '{"edit":"mixed"}' --conditions '{"epochs":5}' \
    --context "Digital Music has 3568 items, 2470 descriptions and 429 brands. Keep the network frozen." \
    -k 3 "$@"
}
review_music
review_music --decision benchmark/reflect/decision.json
```

The first call shows a packet and a deterministic fallback labelled `policy`. Give the agent the packet without the fallback decision to avoid steering its judgment. The second call validates a [recorded coding-agent choice](benchmark/reflect/decision.json). It selects the third candidate, description similarity. Brand coverage is limited. Removing titles hurt all three external DNN seeds. The agent keeps the title signal and proposes a local test of centered descriptions.

For a new task, ask the agent to inspect the actual scoring path, available inputs, failure modes and budget. Have it read `instructions`, `task`, `progress`, `candidates` and `blocked`. It can ask a narrower question if important evidence is missing. Submit the decision with the same arguments using `--decision file.json` or `--decision -` for stdin.

| Decision field | Contract |
|---|---|
| `packet_id` | Copy the SHA-256 ID of the packet reviewed. |
| `choice` | One candidate ID or JSON `null` to abstain. |
| `why` | Explain applicability, alternatives and the main uncertainty. |
| `check` | Name the comparison, controlled inputs and validation criterion. |
| `retest` | Required only for a held idea. Explain what changes on the retry. |

The validator rejects unknown fields, stale IDs, blocked choices and missing rationale. It checks structure and eligibility. The agent and the evaluation harness remain responsible for factual accuracy and actual measurements. A packet ID detects changes to the supplied evidence. It does not authenticate who made a choice.

## Python API

```python
from modelgrove import ExperimentMemory, reflect

def choose_edit(memory, coding_agent, run=None):
    report = reflect(
        "Which extra product signals could improve ranking beyond titles?",
        dataset="music", model="dnn", metric="ndcg@10", direction="max",
        graph="all", memory=memory, run=run,
        baseline={"edit": "mixed"}, conditions={"epochs": 5},
        context="Frozen network. Missing descriptions have zero vectors.",
        k=5, agent=coding_agent,
    )
    return report["decision"]
```

`coding_agent` is a caller-supplied function from a packet dictionary to a decision dictionary. It receives a copy without any proposed decision. Use the agent already running the coding session or an adapter to your harness. The library makes no model calls by itself. For separate calls, pass `decision=...` instead of `agent=...`. Without either, the offline fallback runs. The context string is for the agent. The fallback uses the question and structured fields only.

To close the loop, start with a recorded baseline and an existing validation run. Use `trial_fields` on exactly the trial that implemented the chosen idea. Store the full packet and decision in your experiment log for later review.

```python
def run_trial(db, coding_agent, base_id, trial_id, step, evaluate):
    base = db.get(base_id)
    decision = choose_edit(db, coding_agent, run=base.run)
    if decision["choice"] is None:
        return decision
    with db.track(
        id=trial_id, run=base.run, step=step, baseline=base.id,
        dataset=base.dataset, model=base.model, seed=base.seed, split_id=base.split_id,
        conditions=base.conditions, study=base.study, exposure=base.exposure,
        metric=base.metric, direction=base.direction, ordered=base.ordered,
        hypothesis=decision["why"], **decision["trial_fields"],
    ) as trial:
        trial.finish(evaluate(decision))
    return choose_edit(db, coding_agent, run=base.run)
```

Here the base must match the example's music DNN task, five epochs, mixed config and NDCG@10. Supply a new trial ID and increasing step. The harness implements `evaluate`, records the actual variant and returns a validation score. A raised evaluation error is recorded by `track` and propagated. The next call reads the failure. For multiple hypotheses in a single experiment, log the bundle separately so a gain is not attributed to each component.

## What the packet means

* Use a named graph, `all`, or a trusted implementation graph path. Implementation candidates include parent IDs, the L2 question and guidance, checks, evidence limits and source locators. Memory-only contrasts carry trial IDs for `modelgrove memory show`. Topic links alone do not prove that a playbook caused the result.
* Memory is optional. With it, ModelGrove freezes a ledger snapshot, excludes the target dataset and trials declaring exposure to it, then matches model, metric, direction and any required baseline and condition fields. Use canonical dataset IDs and accurate exposure metadata. Use `--as-of` for reproducible replay. Reuse an old snapshot only when replaying that history. Custom graph content, agent context and input metadata must be screened by the caller.
* Paired gains are direction adjusted. Positive is better for both loss and ranking metrics. Separate datasets, splits and configurations retain separate estimates and failed attempts. Timing is meaningful only within the recorded cost scope.
* Only `run` admits local target observations. An explicit `reflect:<id>` pattern links a trial to a decision. For older trials, a single exact match between the linked playbook action and the hypothesis, or the same intervention fingerprint, can supply attribution. Unrelated attempts cannot override a recommendation. A run fixes one seed. Use a separate run to check replication.
* The shortlist uses lexical retrieval, drops matches below 25% of the peak and divides relevance by the square root of one plus the number already chosen from that source. It returns up to `k` selectable candidates and up to `k` blocked entries. The thresholds are heuristic. Relevance scores have no probability interpretation. The fallback considers candidates at or above 60% of peak relevance. It prefers `confirm`, then `probe`, then `inspect`, and otherwise abstains.

| Status | Meaning |
|---|---|
| `inspect` | Implementation evidence only. Check applicability in code. |
| `probe` | All matched external outcomes improved, with at least two completed seeds in each group. Test locally. |
| `review` | Results conflict or replication is limited. An agent can inspect the tradeoff. |
| `caution` | No matched external improvement. Require an explicit agent choice to proceed. |
| `confirm` | All attributed local outcomes improved. Check a fresh seed. |
| `hold` | Local outcomes tied or regressed without a win. Only a decision with a retest plan can proceed. |
| `blocked` | Local failure with no win. Diagnose the failure first. This ID is ineligible. |

`reflect` reads evidence and returns data. It never writes trial records, edits code, runs training or changes the behavior of `ask`.
