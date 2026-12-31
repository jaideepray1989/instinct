# Ranked memory for architecture research

A Hard Discovery researcher has six chances to improve an incumbent model. Suppose a paper suggests a promising alternative to the first plan. Is it worth spending an experiment on it?

Instinct’s **`stable_ranked`** policy separates when the agent finds an idea from when it decides to train it. The agent consults memory once, using both opening plans. It saves eligible implementations, runs four independent experiments and then compares the alternatives with the researcher’s sixth draft. **Only edit 6 can change.** Validation still decides which model to keep. The [14-task DNN and GR study](../examples/researchers/results/mechanism_memory/README.md) compares this policy with a 700-record library and an equally provisioned researcher without supplied memory.

![Two opening plans guide recall and reflection. The agent saves filtered options for review after four edits. Both final choices are made before edit 5 runs. Validation selects one model.](figures/ranked-memory.svg)

[Run the example](#run-it-locally) · [Follow one decision](#predicting-normalized-load) · [Connect a researcher](#connect-your-own-researcher) · [Check the results](#what-the-35-task-study-measured)

The [fixed-template study](../examples/researchers/results/template_memory/README.md) compares both knowledge bases with the same approved DNN and GR implementations. See the [adapter example](../examples/research_memory/mechanisms.md#use-the-existing-ranked-templates) for the two researcher calls.

The [expanded-library study](../examples/researchers/results/expanded_ranked/README.md) puts the original evidence, the literature supplement and all 700 mechanisms in one search. [Run it offline](#use-the-expanded-library-on-dnn-and-gr) to inspect the decisions on one task.

The [prospective replication](../examples/researchers/results/replication/README.md) compares that same expanded ranker with matched Astra Max on 14 DNN and GR tasks. It uses new decisions and new private samples. The [offline verifier](../examples/researchers/results/replication/verify.py) recomputes the paired comparison from the measured NDCG scores.

## Run it locally

From the repository root, use Python 3.12 on Linux for the recorded example. Review the [draft programs and recorded replies](../examples/researchers/results/ranked_memory/normalized-load.json) and [tabular blocks](../examples/researchers/ranked_blocks/tabular.py) first. The CPU runner executes Python from the checkout.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r benchmark/autoresearch/requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m examples.researchers.ranked_demo
```

The [demo](../examples/researchers/ranked_demo.py) uses recorded Astra Max decisions for one task and trains the six public experiments locally. It needs no API key. Look for `film.direct` as the sixth experiment, validation RMSE near **0.03554**, and `Selected edit 6`. Small numerical differences can occur across CPUs. The archived program identifiers depend on Python’s syntax tree representation.

To check the study tables without training or installing packages, run the following command with Python 3.12 or later.

```bash
python examples/researchers/results/ranked_memory/summarize.py
```

### Inspect any of the 108 programs

With the CPU dependencies installed, the [source inspector](../examples/researchers/results/ranked_memory/programs.py) lists the choices for a task in their original rank order. Add an option name to print its verified Python source. For example, inspect the blend used for letter case.

```bash
python -m examples.researchers.results.ranked_memory.programs discovery.slm.letter-case
python -m examples.researchers.results.ranked_memory.programs discovery.slm.letter-case ngram.blend
```

The inspector combines the [reviewed blocks](../examples/researchers/ranked_blocks/) with the public incumbent or the [archived drafts](../examples/researchers/results/ranked_memory/drafts.json) as needed. It checks each source against its recorded digest without training. Only the normalized-load demo includes the full six-edit history and decision replies.

## How a paper becomes a candidate

### 1. Ask about both plans

The independent researcher proposes a lead and a backup before either has run. The [question builder](../examples/researchers/planning.py) sends the idea and hypothesis of **both** drafts, the public problem, input shape, metric, training and size limits, and the incumbent’s trial and hypothesis. It withholds the draft source. At this point there are no new validation outcomes.

The [memory interface](../core/memory/research.py) has two calls.

```python
recalled = memory.recall(question)
reflection = memory.reflect(recalled)
```

`recall` asks a reader to select evidence IDs from the [knowledge base](../examples/research_memory/README.md). `reflect` checks the question and snapshot, gives the reader the selected evidence and returns the retained records, interpretation and proposed check. A signed comparison from an earlier experiment can inform the interpretation. A paper record and a compatible implementation are required to build a candidate.

The agent owns experiment history, code, filtering and ranking. The memory snapshot stays fixed throughout the session. A stall never triggers a second query under this policy.

### 2. Adapt the evidence to a specific gap

[Grounding checks](../examples/researchers/grounding.py) verify the question, snapshot, retained records, paper fingerprints and architecture family. The operator supplies reviewed `Correction` modules. The [agent](../examples/researchers/reserve.py) offers only blocks whose paper mechanism is eligible. The decision callback selects a named block from that menu. It cannot add arbitrary Python through the reply.

The live adaptation request contains no training examples. If the designer needs descriptive evidence, prepare a summary from the public training split and supply it to the adaptation callback. The demo replays the recorded summary.

Every design identifies a `target` opening plan, an `intent` to strengthen, complement or challenge it, and the proposed `change`. It also records a `gap`, `prediction`, `failure` condition and descriptive `evidence` from the training data. A paper supports the general mechanism. The chosen features, initialization and attachment are local hypotheses to test.

Each block yields two implementations. Let `C(x)` denote the new branch, `P(x)` the targeted opening draft and `I(x)` the original incumbent architecture.

| Families in this study | First implementation | Second implementation |
|---|---|---|
| [DNN ranking](../examples/researchers/ranked_blocks/dnn.py), [generative retrieval](../examples/researchers/ranked_blocks/gr.py), [tabular](../examples/researchers/ranked_blocks/tabular.py) | Standalone `C(x)` | Residual `I(x) + C(x)` with the correction initially zero |
| [Small language models](../examples/researchers/ranked_blocks/slm.py), [sets](../examples/researchers/ranked_blocks/sets.py) | Standalone `C(x)` | Equal blend `0.5 × (P(x) + C(x))` |

Both branches in a composite train together from scratch. The blend averages logits for byte prediction and scalar predictions for sets. Retrieval uses normalized log probabilities and a zero-initialized gate on the residual pointer. The parent of a residual remains the opening incumbent even if another trial subsequently takes the validation lead.

### 3. Filter the compiled programs

A separate reviewer reads each actual implementation and checks three things.

| Check | What must be true |
|---|---|
| `task_fit` | The implementation addresses the requested prediction and metric. |
| `plan_fit` | It tests the claimed change to the named opening plan. |
| `mechanism_fit` | The code implements the mechanism within the paper’s stated scope. |

All three checks must pass for that implementation. A malformed or incomplete verdict discards the batch. A complete verdict can reject just one variant. For example, on [panel match](../benchmark/autoresearch/discovery/quality/tabular/panel-match.md), zeroing the residual readout erased the intended initial contrast. The filter retained the standalone version.

The [probe](../examples/researchers/agent_run.py) uses eight unlabeled training inputs. It checks outputs, gradient flow, response to a readout perturbation and relevant structural properties such as set order invariance. It takes no optimization step. Surviving programs stay in a session-local collection.

### 4. Choose the last experiment

The first two pairs run independently. After edit 4, the researcher drafts edits 5 and 6 from the released results. The fifth draft is fixed. The agent drops programs already tried or identical to either new draft, then assigns neutral labels to the remaining programs and the sixth draft in program-hash order.

The reviewer sees the public task, validation history, leader, fifth draft, training observations and labeled source. The label mapping and paper titles are withheld. For SLM and sets it also sees output scale, peak magnitude and variation across three initializations on the same 64 unlabeled training rows. These profiles flag unstable behavior. They cannot estimate accuracy.

The reviewer returns a full `order`, a Boolean `clear` and a reason for every label. **First place gets edit 6.** The `clear` flag records confidence only. Abstention with `{}`, an invalid vote, no eligible options or a failed initialization check keeps the independent sixth draft. Both edits are chosen before either runs.

### 5. Let validation decide

[Validation](../benchmark/autoresearch/study.py) selects the best eligible model across the incumbent and all six edits using the suite’s tie rule. Trial 2 is the incumbent. Trials 3–8 correspond to edits 1–6. A sixth experiment can lose to a much earlier edit. The evaluator receives the locked choice and runs [held-out scoring](evaluation.md) separately.

## Predicting normalized load

[The task](../benchmark/autoresearch/discovery/quality/tabular/normalized-load.md) gives 16 measurements in four panels. Predict demand when one panel measures utilization and another measures available capacity. The opening lead tried ratios of mean absolute readings. Its backup mixed powers to model capacity.

**What did those plans miss?** Two panels can have the same mean absolute reading and different concentration. For example, `[1, 1, 1, 1]` and `[4, 0, 0, 0]` both average 1 in absolute value. Their root mean squares are 1 and 2. The researcher observed that this variation still predicted demand within a narrow range of mean absolute readings.

The reader recalled [FiLM](https://arxiv.org/abs/1709.07871), where one signal controls the scale and shift of another. The agent chose a specific test. Let the capacity panel scale the utilization panel, keep the shift at zero and learn a positive floor to limit amplification at low capacity.

![The first two panels provide utilization and capacity RMS. A positive inverse gain from capacity scales utilization. A learned readout predicts demand, either directly or as a correction.](figures/ranked-film.svg)

The [reviewed block](../examples/researchers/ranked_blocks/tabular.py) uses `f = 0.5 × exp(log_floor)` and gain `(1 + f) / (capacity + f)`. At unit capacity the gain is 1 for any floor. With all capacity readings zero, the initial floor of 0.5 gives a gain near 3. The implementation adds 10⁻⁸ before each square root. The learned readout can adjust the overall scale separately.

None of the first four edits beat the incumbent’s validation RMSE of 0.06603. The reviewer ranked the direct implementation first. The two RMS measurements had strong, opposite associations with demand, the floor stabilized the ratio, and draft 5 stopped short of testing RMS. The residual retained other panel features whose additional value was unclear. The sixth draft still used mean absolute readings.

| Rank | Sixth experiment | Validation RMSE ↓ | Model selected | Held-out points ↑ |
|---|---|---:|---|---:|
| 1 | `film.direct` | 0.03554 | Edit 6 | 54.24 |
| 2 | `film.residual` | 0.05012 | Edit 6 | 27.72 |
| 3 | Independent backup | 0.08557 | Incumbent | 0.00 |

Only the first row ran in the ranked session. The stress test evaluated each other option in its own six-edit session with the same first five edits. The backup row scores zero because validation kept the incumbent. The ranker saw none of these sixth-edit measurements.

## Connect your own researcher

Use this pattern from a checkout with a trusted draft generator and two JSON callbacks.

```python
from core.memory.research import ResearchMemory
from examples.researchers import agent_run, ranked_blocks


def run_ranked(task_id, reader, decide, draft):
    return agent_run.run(
        task_id,
        policy="stable_ranked",
        memory=ResearchMemory(agent_run.DATA, reader=reader),
        decide=decide,
        draft=draft,
        reviewed_blocks=ranked_blocks.BLOCKS[task_id],
    )
```

- `draft(task_id, released)` returns two trusted dictionaries with `idea`, `hypothesis` and executable `source` defining `build(task)`. Keep this generator the same for your plain control.
- `reader(packet)` answers the [recall and reflection requests](../examples/research_memory/README.md#researcher-interface). `decide(packet)` dispatches on `packet["stage"]` for `adapt`, `filter` and `review`. Give each stage a fresh context. See the [recorded JSON](../examples/researchers/results/ranked_memory/normalized-load.json) for exact response shapes.
- [The 37 blocks](../examples/researchers/ranked_blocks/) are frozen inputs designed for the 35 known tasks. For a new task, supply your own reviewed blocks. The default empty collection leaves the independent proposals intact. `agent_run.run` defaults to [thread-burst memory](../examples/researchers/AGENT.md#when-thread-burst-memory-is-used), so select `stable_ranked` explicitly.
- Inspect `result["decisions"][0]` for reflection, designs, grounding, filter votes, rejections and probes. Inspect `result["decisions"][2]` for the labels, ranking and final action. Decode the validation winner with `result["run"]["lock"]["selected"] - 2`.

**Operational limits.** The general ranker validates vote structure. A stale vote can still use the right labels for the wrong programs. The demo checks the recorded context and program keys before reusing its vote. For a live integration, bind cached replies to the full request, validate profile outputs and handle transport failures in the callbacks. An unhandled `ConnectionError` can interrupt a session. Run untrusted programs in an isolated environment with no secrets or evaluator access. See [security guidance](../SECURITY.md).

### Use the expanded library on DNN and GR

The [expanded ranker](../examples/researchers/expanded_ranked.py) uses the same six-edit policy. After the local setup above, run the example from a trusted checkout. Review the [draft programs](../examples/researchers/results/expanded_ranked/demo.json) before executing them.

```bash
python -m examples.researchers.expanded_demo
```

The example replays recorded Astra Max decisions and fits six public experiments on the CPU. It checks each request against the recorded input digest. If the data, code or numerical environment changes the input, replay stops. To use live callbacks, follow the same contracts as above.

```python
from examples.researchers.expanded_ranked import run


def run_full_library(task_id, reader, decide, draft):
    return run(
        task_id,
        reader=reader,
        decide=decide,
        draft=draft,
        library="combined",
        alternatives=False,
    )
```

| Library | Sources available to the reader |
| --- | --- |
| `original` | 66 notes on 64 papers and the historical trial ledger |
| `literature` | Original sources plus 58 papers and 20 engineering posts |
| `combined` | All of the above plus 300 DNN and 400 GR mechanism records |

The new wrapper defaults to `combined`. Existing agents keep their original defaults. All sources share a limit of four citations per query. The memory interface still consists of `recall` and `reflect`. An adaptation in the library is a hypothesis. A matching reviewed paper must survive reflection before the agent can offer a block. A larger context may cost more and a relevant mechanism can displace another source.

By default the researcher can use only the original reviewed implementation. Set `alternatives=True` to let adaptation choose one block from the original, calibrated and transfer registries. Ten tasks have distinct alternatives. The four others retain a single implementation. This choice precedes the relevance check. The final ranker still compares at most two challengers against the sixth draft, without seeing private scores.

### Compare ranking layers

The [ranking-layer experiment](../examples/researchers/results/rank_layers/README.md) offers one optional implementation per DNN or GR task. It keeps plan-aware recall, reflection, adaptation, off-topic screening and the anonymous sixth-edit vote. It preserves the default policy and training budget.

```python
from examples.researchers import rank_layers

# Inspect the trusted module and its references before running a live researcher.
block = rank_layers.implementation("discovery.dnn.distinctiveness")
print(block.description)
print(block.source)


def run_with_layer(task_id, reader, decide, draft):
    return rank_layers.run(task_id, reader=reader, decide=decide, draft=draft)
```

The layer uses a fixed implementation reference, checked against a digest of the corresponding mechanism record. This reference is separate from the memory response. It cannot authorize an architecture by itself. If reflection drops the reviewed paper for the original block, or the code fails the relevance review, the original backup remains available.

- **DNN** uses [SoftSort](https://arxiv.org/abs/2006.16038) on each of the four item coordinates across all 16 alternatives. Row weights assign a sorted coordinate to nearby original items. A column-normalized average of rank positions supplies a soft percentile in the original item units. One learned scalar controls the adjustment for every coordinate. It starts at zero and leaves the query untouched. An outlier can move closer to the typical range, which can also erase useful information about its magnitude.
- **GR** adapts [RepeatNet’s discovery mask](https://arxiv.org/abs/1812.02646). It sums copy probabilities over eligible occurrences of an item in log space. Only the remaining items receive uniform discovery probability. When category and variant have separate pointers, all combinations they can generate count as reachable. The probability of an unlikely reachable item can fall below that of an unseen one. The original Gaussian scoring rule, features and learned copy odds remain intact.

The raw-rank interpolation, distribution over unseen items and definition of support are local design choices. Predictions and measurements in the example apply to this implementation.

### Choose a signal-based implementation

For the 14 DNN and generative retrieval tasks, the [signal block researcher](../examples/researchers/signal_blocks/) keeps the same full library and offers two implementations for each task. The original reviewed block and the new block share the same paper anchor. The agent chooses at most one in adaptation. It compiles just that implementation as a direct model and a residual. A fresh reviewer checks task, plan and mechanism fit. A final blind vote decides whether one of the surviving proposals should replace the sixth draft.

```python
from examples.researchers.signal_blocks import run


def run_signals(task_id, reader, decide, draft):
    return run(task_id, reader=reader, decide=decide, draft=draft)
```

For **DNN scarcity**, the new block compares each item with the best other item along each attribute. When an item leads, the runner-up sets the reference. A bounded parameter controls how much a deficit matters. A separate feature tracks overall quality. The scorer shares its weights across the slate.

For **GR follow-through**, the new pointer assigns attention to transitions, using source dwell and destination satisfaction. It combines visits to the same item and keeps a broad fallback distribution. The first event has no observed predecessor, so the transition pointer cannot select it directly. The original implementation gives that event a neutral predecessor instead.

These are local hypotheses. Comments in the [DNN](../examples/researchers/signal_blocks/dnn.py) and [GR](../examples/researchers/signal_blocks/gr.py) registries link ingredients to [mechanism IDs](../examples/research_memory/data/mechanisms.json). The evidence reader still exposes only `recall` and `reflect`. Additional registry entries do not authorize more training trials. See the [paired comparison with matched Max](../examples/researchers/results/signal_ranked/README.md).

### Test a mechanism in the opening pair

The [early researcher](../examples/researchers/early_blocks/) is an opt-in DNN and GR workflow. The original lead runs first. A plan-aware search retrieves up to four sources. Reflection must retain a verified paper before the agent can use its implementation menu. The agent chooses a starting hypothesis and an independent relevance check evaluates both structural families, including all three settings of each.

```python
from examples.researchers import early_blocks, expanded_ranked


def run_early(task_id, opening, alternatives, reader, decide):
    return early_blocks.run(
        task_id,
        drafts=opening,
        fallbacks=alternatives,
        memory=expanded_ranked.memory(reader),
        decide=decide,
    )
```

Pass a pair of trusted independent draft dictionaries with `idea`, `source` and `hypothesis`. Supply at least four additional distinct, reviewed alternatives in the same format so a complete abstention can still use six edits. The agent uses the proposed backup before those fallbacks. The two `decide` stages are `adapt` and `filter`. The respective instructions specify the exact response schemas. The callback cannot supply source code.

After each pair, the researcher compares improvements against the incumbent separately on both seeds. It revisits hypotheses under different constraints. For example, a tight DNN head can adjust a relative preference only slightly, while a flexible head can assign more weight to its secondary signals. A tight GR pointer limits the probability assigned to the broader attention distribution. Check `result["edits"]` for the tested sequence and `result["selection"]` for the validation decision.

This policy changes final selection as well as generation. A candidate must improve on the incumbent on both seeds. Among improvements within 0.005 NDCG of the best weaker-seed gain, it favors tighter constraints and smaller models. See the [matched evaluation](../examples/researchers/results/early_ranked/README.md) for results and limitations.

### Choose code from the reflected mechanism

[Source-bound ranking](../examples/researchers/evidence_blocks/) is an opt-in DNN and GR agent. It supports the slate and two-token retrieval interfaces. The same list of reviewed operators is available for every task with a given input layout. The agent first asks about the two independent plans. A paper and the corresponding mechanism record must both survive reflection, with the reviewed contents intact. A changed source requires a fresh review. Arbitrary code from the knowledge base or the reviewer cannot enter the model.

```python
from examples.researchers import evidence_blocks, expanded_ranked


def run_with_mechanisms(task_id, reader, draft, decide):
    return evidence_blocks.run(
        task_id,
        memory=expanded_ranked.memory(reader),
        draft=draft,
        decide=decide,
    )
```

The trusted `draft(task_id, released)` callback supplies two distinct independent programs per pair. Each has `source`, `idea` and `hypothesis`. The reader handles recall and reflection once. The agent asks `decide` to adapt a retained operator to a named plan, then uses a separate relevance review of the actual code. Follow the schema in each request. The agent can abstain at every stage.

| Experiments | Agent behavior |
| --- | --- |
| 1 and 2 | Preserve both independent drafts. Prepare the reviewed candidates without fitting them. |
| 3 and 4 | Keep the lead. Rank the backup and eligible challengers anonymously. Only a clear preference can displace the backup. |
| 5 and 6 | Keep the lead. Repeat the comparison over untried candidates. Drop both versions of a mechanism if edit four failed to beat the prior leader on either validation seed. |
| Selection | Use the standard validation leader, with the benchmark tie rule. |

The researcher logs the source record and local adaptation in `result["decisions"][0]["grounding"]` when a design is proposed. Inspect the review, program fingerprints and any fourth-edit retirement in later decisions. See [operator checks and recorded coverage](../examples/researchers/results/evidence_blocks/README.md) for limitations.

In a [transfer study on 14 separately authored problems](../examples/researchers/results/operator_transfer/README.md), the memory agent scored 36.156 versus 43.854 for matched Max. Only three operator IDs were available across 42 openings. None of the nine trained memory challengers became a finalist. Keep this policy experimental.

#### Keep an independent challenger available

After the transfer study, we added an optional `independent` callback to `evidence_blocks.run`. It receives copies of the untouched public state and both independent drafts only when no grounded candidate survived. It sees no retrieval results. It can abstain with an empty dictionary or supply one operator with these fields.

| Field | Meaning |
| --- | --- |
| `source` | Operator-reviewed Python implementing a trainable `Correction` with a `readout`, under the same trust boundary as `draft` |
| `target` | The plan it addresses, either `fixed_lead` or `replaceable_backup` |
| `hypothesis` | A testable change and its risk |
| `evidence` | A descriptive observation from the public training inputs |

Pass the callable with `independent=author`. The separate `decide` stage named `screen` checks each attachment against both plans before probing. It must return each option ID mapped to `[boolean, reason]`. It cannot supply source. Only reviewed code can run locally. The subsequent blind comparison, retirement rule, budget and validation lock stay unchanged. Independent candidates have an explicit origin and no paper attribution. When the callback is omitted, the original behavior remains available for reproducibility.

We [replayed the six experiments](../examples/researchers/results/operator_transfer/FOLLOWUP.md) in each of 42 archived runs. The fallback used the independent path in 24 openings and the unchanged memory path in 18. The replay recovered 3.580 of the original 7.698 point gap to matched Max. This analysis reuses previously measured scores. The new policy has no independent test score.

#### Save memory for the final experiment

Call `evidence_blocks.run` with `rescue_only=True` and a trusted `independent` author. This option gives the independent proposal priority even when the library has relevant code. It addresses the loss of strong, task-specific designs when a generic published operator happens to be available.

```python
from examples.researchers import evidence_blocks, expanded_ranked


def run_rescue(task_id, reader, draft, author, decide):
    return evidence_blocks.run(
        task_id,
        memory=expanded_ranked.memory(reader),
        draft=draft,
        independent=author,
        decide=decide,
        rescue_only=True,
        cross_initializers=True,
    )
```

1. Screen the independent design at the opening. Run both initial drafts and keep the third experiment. An eligible independent proposal can replace experiment four after a clear review.
2. If that proposal runs, retire its other attachment when either validation seed fails to improve on the previous leader. A timeout consumes its slot, produces no paired gains and also retires the attachment. The agent stops on other invalid programs.
3. Obtain two new drafts after edit four. Compare canonical program fingerprints to exclude drafts and previously tested models. If any independent challenger remains, rank it against the backup and skip memory entirely.
4. Otherwise, query the full library with the **two new plans**, the current leader and the previous pair's validation feedback. Ask for at most one reviewed block after reflection. Adapt it and filter for task, plan and mechanism fit. A residual now wraps the current leader. The fifth edit stays fixed. A replacement for edit six requires a clear preference over the backup. The standard validation rule selects the finalist.

Inspect `decisions[2].get("rescue")` for the evidence and admission trail. A missing key indicates there was no rescue request. A rescue can abstain. The reviewer receives labels and source code, so code style and the history can still reveal origins. The agent uses one independent proposal and up to one additional memory proposal. Six training slots stay fixed. A comparison matching all inference costs would need to account for the extra work on rescue calls.

#### Choose a starting point for a feature cross

The independent `cross_initializers=True` option applies only when reflection retains both DCN and the reviewed `dx-cross-matrix` record. In the `adapt` response, add `"initializer": "distance"` for a nearest-match prior or `"initializer": "alignment"` to favor large projections onto the query. The agent rejects unknown or missing choices for this block. It still compiles only two attachments.

For query **q** and item **x**, the direct score starts at −½‖q − x‖² or q·x. The second option removes the item norm penalty. For example, with q = (1, 0, 0, 0), distance prefers (1, 0, 0, 0) over (2, 0, 0, 0), while alignment prefers the second item. Both learn the full cross matrix. Both residuals start at zero. These starting values are local design choices. The cited paper supports the feature cross. With the option off, the original program and opening schema stay unchanged.

### Tell the researcher which mechanisms it can implement

The [catalogue researcher](../examples/researchers/evidence_blocks/catalogue.py) makes one opening request about two independent plans. The query includes the applicable implementation descriptions and pairs of evidence IDs. A supported pair consists of a general paper anchor and a specific mechanism with its own source. The full library remains searchable. An unsupported idea may still be relevant, but the researcher cannot compile it from free text.

For example, a sequence model may rank a productive visit when the next item is the page **after** that visit. For this gap, the researcher can ask for `pointer` and `gh-left-padding`. Pointer Networks supports attention over input positions. The second record cites NextItNet for a causal convolution with left padding. This local implementation applies the filter to the prefix, attaches its output to the following visit, combines it with satisfaction there and pools the position weights by item. A high dwell on the final page has no observed successor. It cannot vote for an invented thirteenth page.

```python
from examples.researchers import expanded_ranked
from examples.researchers.evidence_blocks import catalogue


def research(task_id, draft, decide, reader):
    return catalogue.run(
        task_id,
        draft=draft,
        decide=decide,
        memory=expanded_ranked.memory(reader),
    )


def control(task_id, draft, decide, author):
    return catalogue.run(
        task_id,
        draft=draft,
        decide=decide,
        independent=author,
    )
```

Use a fresh session for each call. Supply a trusted pair generator `draft(task_id, released)`, a separate decision callback `decide(packet)`, and either the reader or a trusted independent author. See [the author contract](#keep-an-independent-challenger-available). Read the instructions and return schema in each packet. Keep the contexts for the reader, adapting researcher and reviewer separate. Only locally reviewed code may run. The protocol does not sandbox user programs.

| Stage | What the agent can use |
| --- | --- |
| Recall and reflection | The two opening plans, public task information, a list of local implementations for that tensor layout and the selected evidence. Only these two methods call memory. |
| Adaptation | Both the primary paper and the specific record must survive reflection with the exact reviewed content. The researcher selects at most one implementation and names the plan it addresses. |
| Relevance | A reviewer inspects the program in standalone and residual form. Reject off-topic changes before a shape, gradient and symmetry check on unlabeled inputs. The control receives its own relevance check. |
| Ranking | Train four common proposals in pairs. Keep the fifth lead and compare eligible challengers against the sixth backup before training either. The review sees the released history and code. It can keep the backup. |
| Selection | Apply the regular validation rule after all six attempts. Inspect `result["decisions"][0]["opening"]` for the admission trace and `result["decisions"][2]["review"]` for the vote. |

The seven [slate operators](../examples/researchers/evidence_blocks/slate.py) and eight [event operators](../examples/researchers/evidence_blocks/events.py) share the same menu across tasks of their family. The 15 entries are a reviewed subset of 700 mechanism records. None of the menus takes a task ID. Features, priors and placement are local design choices. General paper support does not establish that those choices work.

See the [paired comparison against equally provisioned Astra Max](../examples/researchers/results/catalogue_ranked/README.md) for all 14 tasks. The catalogue changed 11 of 42 finalists and did not establish an improvement, so this option remains experimental.

### Combine the reviewed operator with a tested architecture

For DNN and GR only, set `compose_after_four=True` on either call to [the catalogue researcher](../examples/researchers/evidence_blocks/catalogue.py) above. Use a separate context for the `attachment` decision. The first four edits give the researcher two paired validation measurements per model.

```python
result = catalogue.run(
    task_id,
    draft=draft,
    decide=decide,
    memory=expanded_ranked.memory(reader),
    compose_after_four=True,
)
```

Both the standalone branch and its original residual must have passed the opening review. Otherwise the agent keeps the original survivors. When both passed, the agent keeps the standalone branch and replaces the residual option with a single combination.

1. Start with the draft named during adaptation. Use the current validation leader instead if the named draft timed out or the leader beat it on **both** seeds. If a draft scores 0.80 and 0.83 against a leader scoring 0.82 on both seeds, keep that draft. Its second fit did better.
2. Rebuild the partner and reviewed branch in a single trainable model. Both train from scratch within the standard slot. The branch starts with a 20% share, controlled by one learned scalar.
3. Check the new code against the problem, both opening plans and original idea. The `attachment` callback returns `task_fit`, `plan_fit`, `mechanism_fit` as Booleans and `reason` as text. An incomplete verdict or a failed check removes the combination. The code must also pass shape, gradient, size and symmetry checks.
4. Compare the survivors with the backup under anonymous labels. Use only the released observations and behavior on unlabeled training inputs. The fifth plan remains fixed. The agent chooses edit six before training either final plan. All six experiments count normally.

| Family | What the combination computes | Source for the operation |
| --- | --- | --- |
| DNN | Center each vector of item utilities across its slate. Divide by the square root of one plus its mean square. Compute a weighted average with a learned positive scale. | [Theory-based residual networks, sections 3.2 and 3.4](https://arxiv.org/abs/2010.11644) |
| GR | Mix the two normalized item distributions in probability space. Compute the logarithm of the sum stably so one expert can retain an item that the other considers very unlikely. | [RepeatNet, sections 3.1 and 3.3](https://arxiv.org/abs/1812.02646) |

These references document the attachment rules shared by both workflows. The choice of partner, scale control, overlapping item support and global gate are local design choices. RepeatNet uses a session-dependent gate. The two citations are separate from the evidence retrieved to authorize the original operator.

The [behavior diagnostic](../examples/researchers/evidence_blocks/diversity.py) uses 32 unlabeled training examples at three fixed initializations. It measures top-item disagreement, Jensen–Shannon divergence and differences in the first-order logit response to a shared random direction. It does no fitting. It cannot establish accuracy or equivalence on new inputs. Probe only reviewed, trusted programs.

Inspect `result["decisions"][2]["review"]`. The `attachment` entry contains the partner trial and source fingerprints. The `behavior` entry contains the observations shown to the ranker. In a chosen combination, `grounding["design_anchor"]` records the original paper adaptation and `grounding["anchor"]` records when the new code was assembled. The plan's original target remains unchanged.

See the [public validation replay](../examples/researchers/results/composed_ranked/README.md) for the matched comparison and its limits.

### Learn from public ranking decisions

To calibrate an anonymous sixth-edit vote, use the optional [review wrapper](../examples/researchers/evidence_blocks/calibration.py) with `compose_after_four=True`. This leaves the memory interface and paper checks unchanged. The [ranking audit](../examples/researchers/results/ranking_audit/README.md) found that no change met the stability rule. The option remains experimental.

Use only public histories from separate development work. A history item requires the original review packet, the unmodified reviewer vote and two measured validation differences for **every** candidate in that packet. For each seed, subtract the score of the same validation leader selected by mean after five edits from the candidate's raw sixth-edit score. The agent needs complete histories because treating untested ideas as failures would favor its previous decisions.

```python
from examples.researchers.evidence_blocks import calibration, catalogue

history = [
    calibration.example(item["packet"], item["vote"], item["gains"])
    for item in completed_development_menus
]
audit = []
adjust = calibration.calibrated(decide, history, audit)
result = catalogue.run(
    task_id, draft=draft, decide=adjust, memory=memory, compose_after_four=True
)
```

Keep each workflow's training examples separate. Group related tasks outside this wrapper before deployment. The automatic guard drops every record with the same normalized problem text, including other draws. It cannot recognize a paraphrase. The new decision uses only the original vote and label-free diagnostics available after four edits. The fifth and sixth scores in a current session must remain unavailable.

The ranker learns relative preferences within each menu and gives each historical problem equal weight. Its training target is halfway between the average gain and the smaller seed gain, bounded between zero and the protocol margin. Compare the fitted order with the original vote. A replacement must lead by at least 0.02 normalized units in the full fit and after removing each other problem in turn. This is a sensitivity check. It does not provide a confidence interval. Inspect `audit` for the original vote, number of eligible training tasks, relative scores and smallest lead.

### Write a challenger after four experiments

The experimental [late author](../examples/researchers/evidence_blocks/authored.py) lets the researcher use the first four experiments to write one new architecture for DNN or GR. The original two plans still drive recall. Reflection must retain a paper and a compatible mechanism record together. The memory service has no role in writing code, filtering it or picking winners.

```mermaid
flowchart TD
    A[Two opening plans] --> B[Recall and reflect once]
    A --> C[Run edits 1 to 4 in pairs]
    B --> D[Author one operator]
    C --> D
    E[Untrained fifth plan and backup] --> D
    D --> F[Review relevance and exact source]
    F -->|Rejected or no usable branch| G[Keep backup]
    F -->|Approved| H[Probe standalone and residual variants]
    H --> I[Rank survivors and backup]
    G --> J[Run fixed fifth plan and chosen sixth plan]
    I --> J
    J --> K[Lock best validation score]
```

A useful contrast names two inputs that might swap rank. For example, a retrieval model may give the same recency bonus to every item. A paper about position embeddings suggests learning a feature for each event position. A local experiment can let the size of that bonus depend on satisfaction. An older, highly rated visit could then trade places with a recent, moderately rated one. The interaction and its expected benefit remain hypotheses.

```python
from examples.researchers import expanded_ranked
from examples.researchers.evidence_blocks import authored


def compare_one(task, draft, author, reviewer, approved, reader=None):
    return authored.run(
        task,
        draft=draft,
        author=author,
        decide=reviewer,
        approved_sources=approved,
        memory=expanded_ranked.memory(reader) if reader is not None else None,
    )
```

Use separate researcher contexts for the author, the reviewer receiving `stage="screen"` and the reviewer receiving `stage="review"`. Omit the reader for an independent author with the same experiments. For paired evaluation, replay the same trusted drafts and released histories. The final reviewer sees both the fifth plan and the sixth-slot options before either has trained.

**Trust boundary.** Python execution requires review. Treat proposed code as text. Review the imports, initialization, forward method, memory use and both composed programs in isolation. Provide a task-specific set of SHA-256 digests of the reviewed raw UTF-8 operator strings. For example, use `{authored.digest(reviewed_source)}` and a callback that returns that exact recorded design. Never populate this set automatically from an author response. Empty approvals leave the original backup in place. The draft generator, host programs and callbacks themselves must already be trusted. The structural tests do not sandbox Python.

Read `result["decisions"][-1]["author"]` for the design, source digest, rejection reasons and passing branches. Read `["review"]` on that decision for the ranking and `result["run"]["lock"]` for the validation winner. The [paired study](../examples/researchers/results/authored_ranked/README.md) reports the comparison and the [predeclared conditions](../examples/researchers/results/authored_ranked/PLAN.md) for moving forward.

### Compare two papers after the fourth edit

The [two-paper researcher](../examples/researchers/evidence_blocks/contrast.py) starts from a trusted independent researcher's preferred pair of untrained final plans. The second author can challenge the sixth plan. On the memory path the agent now asks which two paper-backed operations would address gaps in both final plans. This query also includes the opening hypotheses and the four released results, with seed changes expressed relative to the current validation leader. Draft code and unreleased scores stay outside the query.

```mermaid
flowchart TD
    A[Four measured edits] --> B[Independent Max proposes edits five and six]
    B --> C{Give the second author evidence?}
    C -->|Yes| D[Recall and reflect over two papers]
    D --> E{Two supported records?}
    E -->|Yes| F[Compare both and implement one]
    E -->|No| G[Keep the original Max choice]
    C -->|No| H[Compare two independent ideas and implement one]
    F --> I[Review relevance and exact source]
    H --> I
    I -->|No eligible variant| G
    I -->|Eligible| J[Rank standalone and residual variants against Max]
    J --> K[Train fixed fifth and chosen sixth]
    G --> K
    K --> L[Lock highest public validation score]
```

The library stays read-only. The agent verifies the complete normalized mechanism catalogue against a pinned digest. It accepts two retained records for the same family, with different paper URLs and distinct computations. There are 610 records marked `paper` among the 700 mechanisms. A record's citation, scope, locator, limitation and suggested control travel with the selected design. The digest verifies record identity. The independent screen must still check how the submitted operation relates to the paper and both plans. Code execution requires separate source approval.

```python
from examples.researchers import expanded_ranked
from examples.researchers.evidence_blocks import contrast


def challenge_max(task, draft, author, decide, approved, reader=None):
    return contrast.run(
        task,
        draft=draft,
        author=author,
        decide=decide,
        approved_sources=approved,
        memory=expanded_ranked.memory(reader) if reader is not None else None,
    )
```

The trusted `draft` callback supplies a pair of plans for each of the three rounds. Give both arms exactly the same plans. The final pair should contain the original Max choice for edit six, selected before either final experiment has trained. A residual attaches to the **measured leader after four edits**. If the additional author abstains, the original Max choice stays available. An eligible challenger still needs the top rank. Use the same approval, CPU isolation and independent review precautions as in the preceding section.

Inspect `result["decisions"][-1]`. Its `evidence` includes the exact question, snapshot, two records, reflection and check. The independent author receives no supplied evidence. Its `author` and `review` entries preserve the submitted design, decisions and reasons. See the [paired results and evidence](../examples/researchers/results/contrast_ranked/README.md).

### Train the original plan alongside a challenger

The [routing researcher](../examples/researchers/evidence_blocks/routing.py) tests whether a challenger helps when it shares one experiment with the independent sixth plan. Use the same trusted draft function, reviewed source digests and two-paper protocol as above. Choose one mode before the run. This experimental strategy does not change the default researcher.

```python
from examples.researchers.evidence_blocks import routing

result = routing.run(
    task_id,
    draft=draft,
    author=author,
    decide=decide,
    approved_sources=reviewed_operator_hashes,
    memory=memory,  # Use None for the independent author
    mode="adaptive",  # Use "fixed" to keep equal weights
)
decision = result["decisions"][-1]["review"]
```

```mermaid
flowchart LR
    A[Four measured edits] --> B[Two final plans]
    B --> C[Author and screen a challenger]
    C --> D{Eligible alternative and valid ranking?}
    D -->|No| E[Original sixth proposal]
    D -->|Yes| F[Best ranked alternative]
    B --> G[Original sixth proposal]
    F --> H[One jointly trained architecture]
    G --> H
    H --> I[Use the usual validation lock]
    E --> I
```

Keep edit five unchanged. Rank each standalone and residual option against the original sixth proposal. Take the highest-ranked **alternative** even when the original proposal ranks first. A residual may itself contain the earlier validation leader. The two components have separate fresh parameters and share a loss, optimizer, minibatches and the 80-step budget. The combination receives one score. The original sixth model never gets its own fit on that path. This can sacrifice a strong plan.

* **DNN** mixes centered slate scores. The gate uses each model's maximum class probability, its summed squared probabilities and the absolute probability differences summed across the slate. These five inputs are detached from the two predictors. The operation draws on [instance-specific coefficients](https://arxiv.org/abs/1806.07538) and [weighted utilities](https://arxiv.org/abs/2010.11644).
* **GR** attends over events using the four continuous signals and the frequency of the event's group and slot. A second projection predicts the weights for two normalized item distributions. The implementation uses a log-space sum, inspired by [RepeatNet](https://arxiv.org/abs/1812.02646). Both branches may assign probability to the same item.

The features, components and initial weights are local design choices. Both arms use this same architecture code. Only the memory author sees retrieved records. A fixed mixture uses equal weights. The adaptive gate starts there and adds 12 DNN or 20 GR parameters. Before training, the host checks relative score gradients through both experts on unlabeled inputs. A zero initial gate gradient is allowed when both experts agree. No new memory methods are needed. The decision records the original vote, component identities, source provenance and probe. On abstention or failed checks it records the reason for keeping the original pair.

Read the [controlled comparison and worked examples](../examples/researchers/results/routing/README.md) before using this option. The adaptive gate failed the development criteria. Keep the original policies as defaults.

### Isolate the effect of supplied evidence

Use the [matched-library researcher](../examples/researchers/evidence_blocks/matched.py) to compare plan-aware reflection with an independent author who has the same 24 operator implementations. Each DNN problem gets the same DNN catalogue. Each retrieval problem gets the same GR catalogue. The agent pools the original ranked, calibrated, transfer and signal registries by family and removes duplicate implementations. A task ID never selects a particular operator.

```python
from examples.researchers import expanded_ranked
from examples.researchers.evidence_blocks import matched

# Construct fresh callbacks for each task and draw. Replay the same three
# pairs of trusted drafts in both arms, without exposing future scores.
judge = matched.shared_review(blind_reviewer)
runs = {}
for arm, memory in (("U", None), ("K", expanded_ranked.memory(reader))):
    runs[arm] = matched.run(
        task_id,
        draft=make_draft(),
        author=make_author(),
        decide=judge,
        memory=memory,
    )
```

The trusted draft factory supplies the two opening plans, another pair after two results and the final pair after four. Each author receives the same public state and actual operator code. K additionally gets a reflection over the opening plans. Its choices require a retained paper anchor. Verify that both arms had the same eligible choices before interpreting any difference as evidence use. The paper supports a component of a local hypothesis. It does not validate the complete architecture.

Each author returns a block label, a target plan, the change, a contrast and a risk. Only repository implementations can be compiled. The researcher emits two models using the chosen block, one standalone and one residual on the measured leader. A blind screen sees the implementations, the common task and plan information and a description of the local operation. An anonymous reviewer then ranks the survivors against Max's original sixth plan. The fifth remains fixed. Reviewers see no author argument, citations or policy labels. If no candidate qualifies or the reviewer abstains, the agent keeps Max's plan.

Use one `shared_review` instance per paired draw. Identical complete screen and ranking requests receive one shared response, including an abstention. Keep the two author contexts separate. For maximum isolation, use one fresh reviewer context per distinct packet. Code runs as trusted Python on the CPU. Only the local implementation library and independently reviewed draft programs should reach execution.

The [paired public study](../examples/researchers/results/matched_library/README.md) includes decisions, per-task means and sensitivity to individual tasks. Existing defaults remain unchanged.

### Show the author how the scoring layer responds

The optional [readout researcher](../examples/researchers/evidence_blocks/readout.py) gives the two authors the same summary of every standalone block before they choose what to implement. It keeps the earlier opening consultation, plan checks, blind screening and ranking. The screen and final reviewer never see these summaries. Only the host has access to training labels.

For each initialization the host adds and subtracts the same random change to the final linear weight matrix. It repeats this for twelve directions without changing any saved weights. If one direction reliably puts the target near the top across four disjoint batches, the block may expose useful features to its output layer. The statistic below measures consistency across batches, using NDCG@10 credit at each direction averaged over 64 rows. Items tied at the target share the mean credit of their ranks.

1. Subtract each batch's average credit over the 24 signed directions.
2. Multiply those centered values for each distinct pair of batches at the same direction and initialization. Average over pairs, directions and three initializations to obtain `alignment`.
3. Add the square root of positive alignment to the mean perturbed credit to obtain `priority`. The author also sees unperturbed credit. Priority can exceed one. It has no interpretation as fitted performance.

This heuristic can favor a GR model that gives all previously seen items a head start. It can miss useful features that only emerge during training. The author can reject a high-priority option on those grounds. Each task requires 1,800 forward passes on 256 public training rows for the full catalogue. The summaries can be shared across arms and draws under the same training split, implementation and runtime. No optimizer steps or extra validation fits enter the researcher.

Supply SHA-256 approvals for the **full standalone programs**, after reviewing the output of `reserve.compose({"family": family}, block, "direct")` for every block. Pin the hashes independently of the code being executed. The [study manifest](../examples/researchers/results/readout/approved-direct.json) records the checked versions for this study. These hashes detect changes. They do not make arbitrary Python safe. Both draft and residual sources also require review.

```python
import json
from pathlib import Path

from benchmark.autoresearch import engine
from examples.researchers.evidence_blocks import readout

manifest = Path("examples/researchers/results/readout/approved-direct.json")
approvals = json.loads(manifest.read_text())[engine.TASKS[task_id].family]
# Use the callback factories from the matched example above.
judge = matched.shared_review(blind_reviewer)
runs = {}
for arm, memory in (("U", None), ("K", expanded_ranked.memory(reader))):
    runs[arm] = readout.run(
        task_id, draft=make_draft(), author=make_author(), decide=judge,
        approved_programs=set(approvals.values()), memory=memory,
    )
```

The [paired study](../examples/researchers/results/readout/README.md) reports the actual six-edit outcomes separately from a retrospective analysis of 49 possible final edits per history. The latter uses additional validation fits and cannot be used as a live selection policy.

### Estimate what a correction adds to the leader

A strong standalone block can reproduce a ranking the leader already knows. The [complement researcher](../examples/researchers/evidence_blocks/complement.py) gives the author an extra table of training signals at the four-edit decision. It leaves the original plans, memory calls, off-topic screen, blind vote and six-edit lock in place. This is an opt-in development experiment.

The benchmark supplies the leader's source and scores. Its trained weights are unavailable. The host builds an untrained copy of the same architecture at each of three seeds. On 2,048 public training rows it centers each row of item scores and estimates 12 directions in which small changes to the model can move those scores. It uses those directions and the initial scores to construct an orthonormal basis before looking at labels.

The host then perturbs the output weights of each candidate correction, centering its scores in the same way. For GR it probes the pointer with the outer gate open. It projects each score change away from the leader's basis and measures two quantities.

- **Novelty** is the fraction of squared length left after projection. A block can be novel and irrelevant.
- **Signal** rewards remaining changes that consistently favor training targets. Normalize by the original root mean square change, then subtract the expected change under the leader's initial probabilities from the change at the correct item. Average over 256 examples per batch. Multiply the averages for each pair of distinct batches. Finally average across the eight batches' pairs, signed directions and initializations. A direction useful in opposite ways on different batches can give a negative score. The procedure retains no direction or fitted model.

Both authors also see the standalone table. The signals only inform their choice. The reviewer sees the same program and history fields as in the matched study. Interpret the table as evidence about initialization. The [public replay](../examples/researchers/results/complement/README.md) separately checks the ranking against all measured residuals.

Use the matched example's callbacks with the following call. The host must first review the full programs. Pin SHA-256 hashes of the leader source and all full sources returned by `complement.programs(state)` in addition to the standalone approvals. This requires reviewing potential leaders in advance, or supplying the approvals on the host before adaptation. Keep the authors away from the approval set. Run trusted Python on an isolated CPU host. Hashes ensure identity and cannot guarantee safety.

```python
from examples.researchers.evidence_blocks import complement

judge = matched.shared_review(blind_reviewer)
for arm, memory in (("U", None), ("K", expanded_ranked.memory(reader))):
    runs[arm] = complement.run(
        task_id, draft=make_draft(), author=make_author(), decide=judge,
        approved_programs=reviewed_sha256, memory=memory,
    )
```

### Check training gradient agreement

The optional [training diagnostic](../examples/researchers/evidence_blocks/agreement.py) takes the anonymous sixth-edit vote and tests whether another option has stronger initial rankings and more consistent gradient directions. It lowered the average validation score for both authors in the [public menu audit](../examples/researchers/results/agreement/README.md). Keep it disabled for ordinary comparisons.

Use it only when public training targets are available to the host. The model sees inputs alone. At three fixed initializations the host computes NDCG@10 and cross-entropy derivatives on four consecutive 64-example batches from the training split. It averages the six pairwise gradient cosines, assigning zero to a pair containing a zero vector. A lower-ranked candidate must beat the top vote on both measures by more than 10⁻¹² and have positive gradient agreement on two or more matched initializations. The earliest qualifying alternative in the vote wins. No optimizer step, validation measurement or new memory call is involved.

```python
from benchmark.autoresearch import engine
from examples.researchers.evidence_blocks import agreement, contrast

reports = []
reviewer = agreement.reviewer(
    engine.TASKS[task_id],
    decide,
    approved_programs=reviewed_full_program_hashes,
    report=reports.append,
)
result = contrast.run(
    task_id,
    draft=draft,
    author=author,
    decide=reviewer,
    approved_sources=reviewed_operator_hashes,
    memory=memory,
)
```

Both approval sets are specific to the current task. The operator hashes cover raw branch code. The full-program set contains SHA-256 hashes of the exact UTF-8 Python sources for all approved menu choices, including the trusted independent plan. Supply hashes of independently reviewed sources only. If any full program lacks approval, the wrapper keeps the original vote without running the diagnostic. The local report preserves that vote and, when available, the measurements and support counts. Model code runs directly on the CPU and needs a trusted execution environment.

### Try the calibrated implementations

To change the implementation of 15 paper-based hypotheses, import
`calibrated_blocks` from `examples.researchers` and pass
`reviewed_blocks=calibrated_blocks.BLOCKS[task_id]` in the example above.
Keep the same policy, reader, draft generator and reviewer. To list the
changed tasks, run the following command.

```bash
python -c 'from examples.researchers.calibrated_blocks import REVISED; print(*sorted(REVISED), sep="\n")'
```

Each family below changes five of its seven tasks. The other 20 tasks share
the original implementations. Both banks offer 37 blocks across 35 tasks.
Every replacement uses the same paper ID and the same two attachment modes
as its predecessor. These architectural details are local hypotheses for
known tasks. Only the underlying mechanism is attributed to the paper.

| Family | Implementation | What can go wrong |
|---|---|---|
| [DNN](../examples/researchers/calibrated_blocks/dnn.py) | Compare each item with the slate average and its strongest rival. The second feature compresses large gaps. Tied leaders have zero margin. | A large gap can carry information that the bounded feature loses. |
| [GR](../examples/researchers/calibrated_blocks/gr.py) | Learn a bounded attention precision and the odds of copying an item versus a uniform alternative. Sum visit mass for repeated items. | A shared precision can miss changes in uncertainty from session to session. |
| [Sets](../examples/researchers/calibrated_blocks/sets.py) | Begin at a symmetric statistic and learn a small adjustment. For outlier rejection, compare the trimmed mean and the central ranks. | A small adjustment can leave a biased anchor largely unchanged. |

The memory interface still has only `recall` and `reflect`. The agent uses
both opening plans, adapts the retained paper, screens relevance, checks the
program and asks a blind reviewer to rank candidates after four experiments.
A replacement can use only the sixth slot. When comparing implementations,
hold the independent drafts fixed and obtain new adaptation, filter and review
responses for changed programs. The archived votes for the original bank
apply only to their original requests.

The [three-draw comparison](../examples/researchers/results/calibrated_memory/)
found no significant improvement over the original bank. Keep the original
as the starting point. Use the calibrated bank to study which sixth proposals
change validation selection.

### Check whether a late ranking gain is stable

The optional `transfer_ranked` policy changes the agent's DNN and GR
candidates and its validation selection. The benchmark and paper KB are
unchanged. With the same callbacks as above, use the following call.

```python
from core.memory.research import ResearchMemory
from examples.researchers import agent, agent_run, transfer_blocks


def run_transfer(task_id, reader, decide, draft):
    return agent_run.run(
        task_id,
        policy=agent.TRANSFER,
        reviewed_blocks=transfer_blocks.BLOCKS[task_id],
        memory=ResearchMemory(agent_run.DATA, reader=reader),
        decide=decide,
        draft=draft,
    )
```

The [DNN models](../examples/researchers/transfer_blocks/dnn.py) tie weights
across items. For example, the scarcity model learns separate coefficients
for the lead over the strongest rival and for mean quality. The
[GR models](../examples/researchers/transfer_blocks/gr.py) use two signals
to score each visit and pool the probability of repeated visits by item.
Five blocks change in each family. On these tasks the reviewer examines
the number of independent scoring directions, sensitivity to initialization
and whether a parent introduces unrelated features. Other families retain
their original options and ranking instructions.

After six edits the [selection rule](../examples/researchers/transfer_blocks/selection.py)
applies to all DNN and GR tasks, including four with unchanged proposals.
It compares each of the last two experiments with the best model available
after edit four on the same two validation seeds. Require a positive mean
NDCG gain. The worst single-seed loss must be no larger than that mean gain.
For example, gains of +0.006 and −0.003 average +0.0015, so the challenger
fails. Gains of +0.006 and −0.001 average +0.0025, so it passes. Choose the
best passing contender or keep the earlier model. A tie with the earlier
model retains it. Other families use the ordinary validation winner.

This rule uses both existing seeds without an additional fit. Two observations
cannot establish statistical confidence. Inspect
`result["decisions"][-1]["validation_selection"]` for each check, and the
session lock for `selected` and `validation_best`. Each trial ID includes
the two supplied models, so subtract two to get the edit number. A zero
denotes the incumbent.

The [three-draw results](../examples/researchers/results/transfer_ranked/)
show a 0.072-point increase on the 14 DNN and GR tasks relative to current
ranked memory. The estimate is uncertain. Positive transfer fell from 36 to
34 sessions out of 42, so the transfer policy remains experimental.

## What the 35-task study measured

Astra Max supplied the original plans and decisions for seven tasks in each of five families. The stress test held those decisions fixed and used four new evaluations per task. Each evaluation used two held-out panels and three paired refit seeds per panel. Average the four scores per task, then weight all 35 tasks equally. The repeated evaluations share tasks and plans.

| Sixth-experiment policy | Mean points | Wins / ties / losses vs plain |
|---|---:|---:|
| Plain Max, keep the independent backup | 10.266 | — |
| Uniform draw among filtered memory options | 15.717 | 20 / 10 / 5 |
| Ranked memory, include the backup in review | 16.371 | 18 / 13 / 4 |

The [108 rows](../examples/researchers/results/ranked_memory/options.csv) comprise 35 backups and 73 memory options. Of 74 compiled variants, one failed the relevance check. The study evaluated every survivor in a separate path. The [summary script](../examples/researchers/results/ranked_memory/summarize.py) computes the exact expectation of a uniform draw within each task. The extra paths belong to the analysis. A live researcher trains six edits in total.

| Question | Result |
|---|---|
| Did a memory candidate beat the independent sixth draft on raw validation? | 53 of 73 candidates, including 29 of the 34 memory candidates ranked first |
| Did the sixth experiment become the final architecture? | 34 of 73 memory paths and 3 of 35 plain paths |
| Did the final model beat the plain session on held-out points? | 26 wins, 37 ties and 10 losses across the 73 memory paths |

In the CSV, `rank` is the original review order, `validation` is the sixth program’s two-seed mean, and `points` measures the model selected on that path. `selected_edit=0` denotes the incumbent. `sixth_program` is the submitted candidate’s study digest. The table supports aggregate verification. Repeating the private measurements requires the evaluator’s sealed data.

**How much did ranking add?** Uniform selection retained 89.3% of the observed gain over plain Max. Ranking contributed an additional 0.654 points on average. This comparison includes the option to keep the backup. It cannot isolate the effect of retrieval from the work of designing, reviewing and filtering extra candidates. A stronger control would give a memory-free researcher the same candidate count and review budget.

**Where did it fail?** SLM and tabular accounted for 96.4% of the net improvement over plain Max. On [literal style](../benchmark/autoresearch/discovery/quality/slm/literal-style.md), a clear first choice improved both validation seeds but lost 15.71 points against plain Max on held-out data. The other memory candidate did even worse. Confidence and validation agreement can both miss a generalization failure. These results describe previously studied tasks. They do not establish transfer to new architectures.
