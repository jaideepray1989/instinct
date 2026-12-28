# Independent search with optional Reflect feedback

For AutoResearch, let the coding agent design and score its first three experiments without seeing the KB. Keep its strongest validation result as the reference for all follow-ups. Give it the option to ignore every suggestion. The same keep rule applies to all ideas.

The Python examples use the [installed package](docs/quickstart.md#try-the-assistant), `instinct_core`. When running directly from this checkout, import `core` instead.

```mermaid
flowchart TD
    A["Agent proposes three edits"] --> V["Validate against starter"]
    V --> W["Keep best local result"]
    W --> F{"Use Reflect?"}
    F -->|Yes| G["Filter by task, inputs and prior attempts"]
    G --> C["Optional ideas and counterevidence"]
    F -->|No| B["Agent proposes three follow-ups"]
    C --> B
    B --> S["Validate against current winner"]
    W --> K["Keep best validation score"]
    S --> K
```

Use the two-round adapter when the harness controls proposals and validation. The caller provides a fresh ordered run with a single completed starter in the ledger. Its config includes `signals`, the active input names. Each proposal is a dictionary with `hypothesis` and `config`, including the signals used. For a full example with fixture scores, see [the search tests](tests/test_critique.py). For real model scoring, see [the matched experiment](benchmark/autoresearch/README.md).

```python
from instinct_core.autoresearch import search

# This mapping belongs to the runner. Keep it out of the first agent prompt.
scope = {
    "available": ["title", "desc", "pop", "graph"],
    "actions": {
        "ranking/description": {"add": "desc", "requires": ["title"]},
        "ranking/no_pop": {"drop": "pop"},
        "ranking/graph": {"add": "graph"},
    },
}

result = search(
    "Improve product ranking using the available catalog and reviewer signals.",
    memory=db, starter="target/dnn/starter",
    propose=coding_agent, evaluate=validate_config,
    scope=scope, baseline={"edit": "mixed"},
)
print(result["independent_winner"], result["winner"])
```

`coding_agent(question, history, evidence)` returns three distinct proposals per call. It receives copies of the validation history. The first call gets only the starter and `evidence=None`. The second gets the starter, all three results and the filtered review. A follow-up may include a `decision` matching the choice contract below. Unattributed ideas need no decision. `validate_config(config)` must return a finite score on the same validation data. The adapter logs each result, uses the current winner as its reference and keeps the earliest best score. Evaluator exceptions are logged and propagated. Omit `scope` for an unaided run. Use a separate clean run for each search.

### Using the filter in an existing harness

Call `instinct_core.reflect(..., mode="critique", scope=scope, memory=db, run=run_id, baseline=...)` after the first round. The CLI accepts `--mode critique --scope '<JSON>'`. Use the same dataset, model, metric, direction and conditions as the validation run. Freeze the snapshot with `as_of` for replay. The filter requires an ordered starter followed by three or more distinct completed hypotheses tagged `independent`, paired to that starter. Include `config["signals"]` on every row. Keep KB tags and playbooks out of the blind run.

* The runner maps a known evidence ID to one signal to add or drop and any required inputs. It supplies the list of usable inputs after checking local constraints such as coverage and cost. Unmapped actions are excluded. The filter sees up to 20 retrieved matches. A relevant action outside that pool can be missed.
* A new suggestion must be feasible, unexplored in the supplied run and supported by gains on at least two distinct external seeds per matched group with no contrary outcomes. A separate field shows at most one conflicting or unfavorable comparison for an active decision. A warning can motivate an ablation. It cannot be selected as a positive intervention.
* The packet reports gaps to the best local score, the number rejected by reason, and hashes of the scope and history. There is no default recommendation. Without a callback or submitted choice, `decision` is null. An empty shortlist is valid.
* The harness controls isolation. Use separate agent contexts and restrict early access to KB files, prior decisions and held-out results. The API checks the ledger and tags. It cannot verify what the agent read elsewhere or prove that an entire model improvement came from one signal.

## Review paper insights during a plateau

[The Astra High experiment](benchmark/paper_memory/README.md) uses the same review API with seven [architecture-specific graphs](benchmark/paper_memory/graphs/). It supplies up to two paper insights after four fixed validation trials. Each suggestion carries a transfer limitation and a proposed test. Abstracts receive `inspect` status because they provide no compatible experimental ledger. [See the paired results](benchmark/paper_memory/RESULTS.md) and [30 arXiv sources](benchmark/paper_memory/PAPERS.md).

## Combined Reflection

Use `reflect(..., mode="combined", graph=graph, scope=scope, k=2)` when the agent can edit specific architecture settings and has access to validation measurements from related tasks. The [Astra High study](benchmark/combined/README.md) includes an [executable example](benchmark/combined/README.md#inspect-a-decision) and a [three-arm comparison](benchmark/combined/RESULTS.md).

The caller supplies a JSON-compatible scope. Use this mode with a curated graph and validation history. The caller is responsible for excluding held-out information, related datasets that overlap the target, and comparisons that changed more than one setting. The [study adapter](benchmark/combined/protocol.py) builds this scope from the public trial prefix and a [fixed list of source tasks](benchmark/combined/history.py).

| Field | Contents |
|---|---|
| `choices` | Map each architecture axis to its distinct allowed string values. |
| `trials` | Ordered observations with a complete `config`, finite validation `score`, positive integer `elements` and boolean `eligible`. |
| `track` and `incumbent` | Use `quality` or `perf` (model size) and the one-based index of the leading eligible trial. |
| `actions` | A list of proposed `axis`, `value`, graph L2 ID in `paper`, a description in `analogy` and a list of `contrasts`. |

Each contrast names the `donor` task, its `axis`, string values `before` and `after`, distinct positive trial numbers `from_trial` and `to_trial`, and the donor `metric`. Supply `gains` for at least two matched validation seeds, oriented so that positive means improvement, and `size_delta` as one minus the ratio of new to old element counts. The API checks the shape, rejects direct target matches and duplicate pairs within an action, and rejects a stale decision if the underlying scope changes. To include [learned architecture experience](benchmark/combined/EXPERIENCE.md), supply both `memory=db` and `experience_study=name`. The CLI equivalents are `--memory PATH --experience-study NAME`. Use `as_of` or `--as-of` to pin the ledger snapshot. Omit these options to reproduce the original review.

The output includes the local validation gaps, evidence and source links for each untried probe, and the donor comparisons behind each count. A paper motivates a hypothesis. A mixed or adverse result on a related task stays visible. The agent can choose one idea or abstain. A submitted decision uses `packet_id`, `choice`, `why` and `check`. Call again after recording new trials. No default choice is made.

## Direct review for an individual decision

Use `reflect` to give a coding agent a specific decision. Which piece of evidence applies to this code, and what validation result would change the decision?

Use the [ranking tutorial](core/tutorial.py) to exercise the decision interface. Its artificial inputs and scores are generated locally. Use a separate ledger with representative measurements to make actual research decisions.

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

The following example starts with a fresh [tutorial ledger](MEMORY.md). From the checkout root, obtain a review packet and submit a decision bound to that packet. The example selects the description feature if it is eligible. On your own task, let the agent choose or abstain after reviewing the packet.

```bash
python -m core memory --db .grove/tutorial-review.db seed
review_ranking() {
  python -m core reflect ranking "description brand" \
    --memory .grove/tutorial-review.db --dataset target --model dnn \
    --baseline '{"edit":"mixed"}' --conditions '{"slates":128,"candidates":20}' -k 3 "$@"
}
review_ranking > .grove/packet.json
python - <<'PYTHON' > .grove/choice.json
import json
from pathlib import Path
packet = json.loads(Path(".grove/packet.json").read_text())
ids = {candidate["id"] for candidate in packet["candidates"]}
print(json.dumps(dict(
    packet_id=packet["packet_id"],
    choice="ranking/description" if "ranking/description" in ids else None,
    why="Both artificial populations have a second text signal.",
    check="Compare NDCG on matched target slates with and without that score."
)))
PYTHON
review_ranking --decision .grove/choice.json
```

The first call includes a deterministic fallback labelled `policy`. Give an agent a copy without the fallback decision to avoid steering its judgment. The second call checks the packet ID and eligibility. It runs no training.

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
from instinct_core import ExperimentMemory, reflect

def choose_edit(memory, coding_agent, run=None):
    report = reflect(
        "Which extra product signals could improve ranking beyond titles?",
        dataset="target", model="dnn", metric="ndcg@10", direction="max",
        graph="all", memory=memory, run=run,
        baseline={"edit": "mixed"}, conditions={"slates": 128, "candidates": 20},
        context="Measure both variants on the same simulated slates.",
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

Here the base must match the example's target task, 128 slates of 20 candidates, mixed config and NDCG@10. Supply a new trial ID and increasing step. The harness implements `evaluate`, records the actual variant and returns a validation score. A raised evaluation error is recorded by `track` and propagated. The next call reads the failure. For multiple hypotheses in a single experiment, log the bundle separately so a gain is not attributed to each component.

## What the packet means

* Use a named graph, `all`, or a trusted implementation graph path. Implementation candidates include parent IDs, the L2 question and guidance, checks, evidence limits and source locators. Memory-only contrasts carry trial IDs for `instinct memory show`. Topic links alone do not prove that a playbook caused the result.
* Memory is optional. With it, Instinct freezes a ledger snapshot, excludes the target dataset and trials declaring exposure to it, then matches model, metric, direction and any required baseline and condition fields. Use canonical dataset IDs and accurate exposure metadata. Use `--as-of` for reproducible replay. Reuse an old snapshot only when replaying that history. Custom graph content, agent context and input metadata must be screened by the caller.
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
