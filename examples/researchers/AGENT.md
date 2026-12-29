# Memory-assisted research on Hard Discovery

The Hard Discovery researcher gets six experiments in three pairs. The independent researcher proposes both edits first. The agent can keep the pair or replace only the backup with a task-specific architecture. It cannot add a training run.

The default thread-burst policy and the paper-grounded opening policy cover 35 tasks, seven each for DNN ranking, generative retrieval, sets, small language models and tabular models. The full benchmark retains all 50 tasks, including temporal and vision.

## How the agent uses both research plans

The policy decides **when** to use memory. Every consultation follows the same [planning steps](planning.py) before the agent spends a training slot.

1. **Recall and reflect.** The agent includes the idea and hypothesis of both untested drafts in the question. It adds the public problem, family, input shape, metric, training and size limits, the leader's trial and available hypothesis, and the most recent completed pair when available. The memory reader sees these summaries without source code. Reflection uses the same question and the retrieved evidence.
2. **Adapt.** The researcher picks a draft to strengthen, complement or challenge. It explains the concrete change and what would falsify the hypothesis. The agent verifies the cited mechanism and compiles the proposed architecture. The fixed lead still runs even when the adaptation targets that lead.
3. **Filter off-topic proposals.** A separate callback checks whether each compiled candidate addresses the task, tests the stated change to the selected plan and implements the cited mechanism. It does no ranking. Missing or malformed checks keep both independent drafts. The three-way thread-burst comparison requires both challengers to pass before the agent probes either one. Ranked openings drop individual off-topic variants.

For example, suppose the lead estimates a sensor reading from the mean of all observations. A paper on pairwise relations could motivate weighting readings by local sensor density. That complements the lead if the task calls for correcting uneven spatial coverage. If the task asks for the count of sensors reporting a fault regardless of location, the same weighting serves a different objective.

The filter is a model judgment and can make mistakes. Inspect `decisions[i]["plan"]` for a single adaptation or `decisions[i]["design"]` for a pair, and `decisions[i]["filter"]` for a complete verdict. Passing establishes no measured gain.

## Rank variants against the opening backup

Pass `policy="ranked_open"` to the [session example below](#generate-one-paper-grounded-opening-experiment). This policy supports all 50 Hard Discovery tasks. Memory still exposes only recall and reflect. The [researcher](variants.py) generates alternatives and decides which experiment to run. The independent lead runs in edit 1. Only edit 2 is contested. Edits 3–6 run independently, even if validation plateaus.

1. After plan-aware recall and reflection, return one entry per eligible paper in `adapt`. Each entry contains `target`, `intent`, `change`, `gap`, `prediction`, `failure`, `block` and `head`. Return `{}` for an unsupported transfer. Choose an approved specialist block and head. For temporal and vision tasks use the supplied fixed branch, a null block and a linear readout.
2. For each proposed mechanism the compiler holds the block and readout fixed. It builds a standalone model and a zero-start residual on T2. The two architectures test whether the signal can replace the incumbent representation or adds value alongside it. The paper supports the mechanism alone. Both attachments are local hypotheses.
3. A separate `filter` call checks each implementation using its exact candidate key, such as `fourier.direct`. Reject off-topic, duplicate and unsupported variants. Probe survivors on training inputs without labels, optimization or validation. Only the winner can use a training slot.
4. In a fresh `review` context, compare the surviving programs and the independent backup against the fixed lead. The callback sees code under neutral labels sorted by program hash. Paper titles, proposal rationales and the backup label are withheld. Code style can still suggest the author. Return a full permutation in `order`, a Boolean `clear`, and a reason for each label in `reasons`. A challenger must rank first with a clear edge over the runner-up. Otherwise the backup runs. The clarity judgment is qualitative.

For example, with two retained mechanisms and no exclusions, four variants and the backup enter review. Inspect `decisions[0]["labels"]` to decode the order after the vote. The same record contains `designs`, `grounding`, `filter`, `probes`, `rejected` and `review` when those stages run. A variant missing from the training log has no measured score. Compare the winning program to the actual backup in a paired plain run. Run `python -m unittest tests.test_autoresearch_variants` to exercise both acceptance and fallback.

## Rank opening ideas for the last experiment

Use `policy="protected_ranked"` with [agent_run.run](agent_run.py) to preserve the first five independent edits. This policy supports all 50 tasks. Its [candidate bank](reserve.py) lives for one session.

1. At the opening, use both draft plans for recall and reflection. The researcher can use descriptive statistics from the training examples. For each retained mechanism, `adapt` chooses a reviewed block and returns the same fields as a ranked opening, with a text field named `evidence` in place of `head`. The explanation should distinguish the paper mechanism from the local hypothesis.
2. Build direct and residual candidates. Check task, plan and mechanism fit separately for each program in a fresh context. Probe survivors without fitting. The first two pairs still run as drafted. No further memory queries occur.
3. After four edits, a separate ranker sees the released history, the proposed fifth edit, training observations and anonymously labeled source for the sixth draft and surviving alternatives. Neither final score is available. Return the same ranking format as above. First place wins, even with a small edge. Here `clear` records confidence for analysis. Abstain with `{}` to keep the independent sixth edit. Missing candidates or an invalid ranking also preserve it.
4. Commit both final choices together, then run them. Validation selects the final architecture under the usual budget. Check `decisions[0]` for provenance and exclusions, then `decisions[2]` for the label map, ranking and any replacement.

```python
from examples.researchers import agent_run, reserve


def compare_final_slot(task_id, memory, decide, draft, reviewed):
    blocks = [reserve.ReviewedBlock(**entry) for entry in reviewed]
    return agent_run.run(
        task_id, policy="protected_ranked", memory=memory,
        decide=decide, draft=draft, reviewed_blocks=blocks,
    )
```

Each trusted entry contains `card`, `name`, `description` and `source`. Supply a reviewed module defining `Correction(nn.Module)` with a trainable `readout` and task-shaped outputs. The wrapper handles retrieval normalization, zero initialization of residuals and the visible-pixel mask for inpainting. The [integration test](../../tests/test_autoresearch_reserve.py) includes a small Fourier example. Run `python -m unittest tests.test_autoresearch_reserve` to check the complete path.

**Treat the block library and independent drafts as executable Python.** Review them before use. The decision callback can select a listed name, never supply new code. The probes check numerical behavior and provide no security isolation. Keep private panels and the evaluator outside the researcher environment. Account for the extra design and review work separately from the six training experiments.

## Check stability before the final experiment

The [ranked memory walkthrough](../../docs/ranked-memory.md) traces this policy through a complete six-edit run. Try `python -m examples.researchers.ranked_demo` with the CPU dependencies to replay the normalized-load example. The [study blocks](ranked_blocks/) supply the reviewed inputs for the 35 evaluated tasks.

Pass `policy="stable_ranked"` to the same `agent_run.run` call above. Outside SLM and sets this follows `protected_ranked` exactly. In the two target families, supply trusted blocks with meaningful standalone predictions. Keep the `adapt` reply format and give each review stage its own context.

1. **Design for the input.** For short byte windows, identify the relevant boundary, share features across positions and avoid overconfident logits on ambiguous examples. For sensor sets, prefer symmetric statistics with a natural scale and small, trainable adjustments. The reviewed paper supports the mechanism. The adaptation and its initialization are local hypotheses.
2. **Preserve useful features.** Build a standalone challenger and a second variant that averages its output with the opening draft named in `target`. SLM blends average logits. Set blends average scalar predictions. Both branches train jointly from scratch with the same optimizer and time limit as other candidates. No fitted weights are reused. Filter the actual programs separately for task, plan and mechanism fit, then probe survivors.
3. **Check initialization.** The final ranker receives `initialization` under the same anonymous labels as `candidates`, including the independent backup. Three initializations share 64 unlabeled training inputs. For logit differences or scalar predictions, compare the root mean square output, maximum absolute value, and root mean square of the per-example standard deviations across seeds. A zero spread can simply indicate a zero-initialized readout. These measurements do not estimate accuracy.
4. **Choose the sixth edit.** Check whether an alternative adds information beyond the fixed fifth draft. Consider the risk of unstable scale, especially when validation differences are small. A complete ranking elects the first option. The ranker can abstain. A missing or failed initialization check also keeps the backup. Official validation still chooses the final model.

Inspect `decisions[2]["initialization"]` alongside the label map and review reasons when ranking occurs. A chosen blend records the partner role and source fingerprint under `grounding.adaptation`. The [tests](../../tests/test_autoresearch_reserve.py) check deterministic diagnostics, two-branch gradients, anonymized review and fallback. These are behavioral checks for trusted Python. Use separate environments when accepting external models.

## Generate one paper-grounded opening experiment

Use `policy="grounded_open"` to test an idea from the literature in the second edit. The researcher sees the public incumbent (T2), both drafts, the validation target and the approved task-specific blocks. It chooses a standalone model or a residual correction. A distinct, grounded proposal that passes the relevance filter and training-input probe gets the reserved slot without a ranking vote. Abstention or a failed check keeps the backup.

| Edit | Source |
|---|---|
| 1 | Independent lead |
| 2 | One verified paper adaptation or the independent backup |
| 3–4 | Independent drafts informed by validation from the opening pair |
| 5–6 | Independent drafts informed by validation from both earlier pairs |

The agent never consults memory again in this session, even after a stall. The independent proposals can still respond to the observed results. The opening policy always uses the specialist library and requests a single adaptation, regardless of the thread-burst flags `specialize` and `tournament`. An empty evidence set skips adaptation. Policy `"4"` uses the earlier fixed correction library and a reviewer after filtering.

```python
from core.memory.research import ResearchMemory
from examples.researchers.agent_run import DATA, run


def opening_session(task_id, read_json, decide_json, independent_pair):
    return run(
        task_id,
        policy="grounded_open",
        memory=ResearchMemory(DATA, reader=read_json),
        decide=decide_json,
        draft=independent_pair,
    )
```

The [opening prompt](agent.py) requests a JSON object with `anchor=2`, `card`, `block`, `head`, `mode`, `gap`, `prediction`, `failure` and the [adaptation fields](#connect-a-researcher), or `{}` to abstain. Inspect `result["decisions"][0]` for the action, reason and available grounding record. Trial 4 corresponds to edit 2. Measure the effect against the same independent draft generator and inspect the final validation lock. A good second edit may change later decisions even if another model wins.

## When thread-burst memory is used

With the default policy `"5"`, the opening pair runs independently. If neither edit clears +0.005 NDCG@10 or reduces error by 3% relative to the leader entering the pair, the next pair is a thread-burst opportunity. Only edits 3–4 and 5–6 can use memory. The agent can decline either time. Count every task, even when no stall occurs.

The [thread-burst checks](burst.py) use only released validation history and code.

| Check | What the agent evaluates |
|---|---|
| Leader | The agent calculates the score needed to clear the practical margin over the current leader. The designer must cite a recent trial with two complete validation results and explain why the branch could outperform both the leader and the fixed lead. |
| Generalization | The agent highlights opposite signs across seeds. It shows paired gains against the original reference and the current leader. The reviewer looks for a validation-specific shortcut and checks whether the proposed mechanism addresses it. |
| Opportunity cost | The agent checks whether the backup duplicates the lead or an earlier program and how many edits remain. The reviewer weighs the lost experiment against the expected benefit of the correction. A displaced idea may never return. |

A small improvement can change the leader without clearing the practical margin. For example, a stalled pair might raise NDCG from 0.800 to 0.802. The next target is 0.807. If the pair spent the fourth edit, there are no further slots after the upcoming pair.

The three assessments are judgments made before fitting. Only the final benchmark can confirm transfer. An incomplete review keeps the backup. The early exploration rule below allows uncertainty about the size of a gain.

## What the paper supports

Every memory-assisted challenger must use a mechanism from a paper returned by `recall` and retained by `reflect` for this exact question and snapshot. The [agent's source registry](grounding.py) checks the complete paper note against a reviewed fingerprint, then restricts the designer to approved combinations of task family, paper and implementation block. A signed trial comparison can inform the choice but cannot authorize a mechanism on its own.

| Example | Paper component | Local decision |
|---|---|---|
| DNN ranking with `dcn/outer` | [DCN V2](https://arxiv.org/abs/2008.13535v2) uses explicit feature crosses. | The agent can test all query–item products plus item features. This is a local approximation of the crossing idea. |
| Sets with `relations/density` | [Relation Networks](https://arxiv.org/abs/1706.01427) apply a shared function to object pairs and pool the results. | The agent can test Gaussian weights at several distances between sensors. The kernel and scales are local choices. |
| Retrieval with `pointer/factors` | [Pointer Networks](https://arxiv.org/abs/1506.03134) attend over input positions. | The factorized block bypasses that attention. The agent rejects the pairing even when the pointer paper was retrieved. |

The adaptation packet separates `mechanisms` from the local `branches`. The agent checks both challengers before probing either. If one uses an unsupported pairing, both independent drafts stay in place. The same source checks apply to single proposals. Independent drafts and the existing parent remain the responsibility of the trusted draft provider.

Use `decisions[i]["grounding"]` to audit a compiled challenger by mode. Its `paper` entry contains the title, link, supported component and the knowledge base's caution and suggested control. Its `adaptation` entry identifies the local features, head, attachment, parent and program fingerprint. The record also includes the snapshot, trial anchor and a prospective validation test. The official trial hypothesis is built from these fields. Free-text reflections, predictions and review comments remain unverified judgments in the trace. A citation establishes neither a reproduction of the entire paper nor an expected benchmark gain.

The registry checks the bundled notes offline. It does no live literature search. To admit a new block, check its actual forward path against the paper, document the local changes in the menu, then register its family, paper and block in `BLOCKS`. A new or edited paper note needs a separate review of the source, scope and limitation before updating `PAPERS` and `MECHANISMS`. The digest is SHA-256 of the UTF-8 canonical JSON returned by `core.memory.records.encode` for the full paper record. Changes to unrelated records leave these approvals intact.

## Choose the second experiment

The [selector](selection.py) requests two designs for the same plateau. One must solve the task on its own. The other augments the validation leader. The two designs may use different blocks or readouts. The agent checks both models on training inputs without fitting. If either design is invalid, the independent pair stays intact.

A separate reviewer compares three source programs, including the independent backup. It sees the fixed lead, the leader, released results, loss traces, the spread between the two leader fits and the retained evidence records. Candidate letters follow a deterministic ordering of the program hashes. To keep the comparison blind, the agent withholds the plan-aware question, reflection prose, adaptation rationale and filter verdicts. Source structure can still reveal the origin.

The reviewer orders the three programs and judges each one on four questions.

1. Does the representation cover the essential signal within the training budget?
2. Is that signal likely to transfer to new samples?
3. Could the candidate clear the leader’s practical margin and outperform the fixed lead?
4. Would losing it sacrifice a valuable hypothesis that no other draft or prior attempt covers?

A **strong** option passes the first three checks. A strong backup with a unique hypothesis is protected. Otherwise a clear first-place challenger has to be strong to win on merit. In a close ranking, a strong backup in second place takes precedence over a marginal first-place alternative.

**Early exploration** can spend edit four on a standalone candidate if the backup is weak, the standalone passes the first two checks and it ranks first or a close second. This exception applies after protecting a clear, strong winner. It lets the agent test a simpler representation while two experiments remain. The final pair never uses the exception. The agent records the route as `ranked`, `explore`, `protected` or `keep` in each completed comparison. An exploration choice can differ from the reviewer’s top rank. Every replacement counts against the same six-edit budget.

For example, a compact model might encode every relevant interaction using just one pooled statistic. If it narrowly trails a backup with no credible path to the improvement target, the agent may spend edit four on that standalone. The identical ballot at edit six keeps the backup. Check the selected route, the two alternatives, and all three grades in the decision trace. The official benchmark still locks the eligible model with the best validation score.


## Build a challenger at a plateau

The [task-specific implementation library](specialists/__init__.py) exposes a menu of blocks for each paper mechanism retained by reflection. The designer sees the public problem, leader source, two drafts, recent validation contrasts and this menu. It chooses how to represent the signal and how to attach the new block. No task ID selects an answer.

| Family | Example choices |
|---|---|
| [DNN ranking](specialists/dnn.py) | Query–item products, deviations from the slate centroid, pooled slate context |
| [Generative retrieval](specialists/gr.py) | Bind signals to visits, condition on recent context or learn separate group and slot scores |
| [Sets](specialists/sets.py) | Measure spread, compare pairs or pool by multiscale spatial density |
| [Small language models](specialists/slm.py) | Encode bytes and character classes relative to a boundary, keeping the sides of a gap separate |
| [Tabular](specialists/tabular.py) | Modulate downstream panels, compare matched sensors or pool Fourier features |

For example, when the signal depends on how crowded a sensor's neighborhood is, a global average treats isolated and clustered readings alike. A designer could choose `card="relations"`, `block="density"`, `head="linear"` and `mode="direct"`. That challenger learns how to combine measurements pooled at several spatial scales. It can lose if neighborhood density is incidental. The reviewer compares the compiled source against the leader and **both** drafts before either experiment runs.

- `direct` builds a standalone model. This tests whether a focused representation can replace a poor assumption in the leader. The original leader remains eligible for final selection.
- `residual` adds a branch whose last layer starts at zero. It preserves the parent model's initial prediction. The entire model trains from scratch, including the parent.
- `linear` learns a readout on top of the selected block. The encoder may itself contain trainable nonlinear layers. `nonlinear` adds a learned hidden path alongside these features.

The operator validates all choices against reviewed fragments. It never executes text written by the model. Rejections keep the independent backup and consume no extra training slots. The only memory operations are `recall` and `reflect`.


## Run a local check

Follow the [CPU setup](../../docs/quickstart.md#train-and-score-a-model) with Python 3.12. Run from the checkout root.

```sh
python -m pip install -r benchmark/autoresearch/requirements.txt
python -m examples.researchers.agent_run --list-burst
python -m examples.researchers.agent_run --check-specialists
work=$(mktemp -d)
python -m examples.researchers.agent_run --demo "$work/session.json"
```

The listing command prints the evaluation cohort. The specialist check probes the full compiler library on one public incumbent per schema without fitting or reading labels. Of 57 paper and block pairings, 47 are currently approved for memory-assisted use. Two heads and two attachment modes give 188 eligible compositions before per-task evidence checks. The demo runs the single-challenger review with the bundled Ada drafts and scripted callbacks. See the [selection tests](../../tests/test_autoresearch_agent.py) for three-way ballots. Inspect the first stalled decision in the JSON for its `grounding` record and reasons for retaining the backup. Trial 2 is the incumbent. Trials 3 to 8 are the six edits. The optional `--check-all` command checks the earlier correction library across all 50 public incumbents without fitting models.

## Responsibility for each decision

| Component | Responsibility |
|---|---|
| [Memory](../../core/memory/research.py) | `recall(question)` retrieves scoped paper and experiment records. `reflect(recalled)` checks the snapshot and citations, then returns an answer, limitations, a test and the retained sources. |
| [Research agent](agent.py) | Choose when to consult memory, adapt a mechanism to the plans, filter off-topic candidates and request comparative review where the policy calls for it. |
| [Implementation library](corrections.py) | Map a cited, supported mechanism to a reviewed PyTorch branch for the public input schema. |
| [Local operator](agent_run.py) | Release only participant information, run the agent's training-input checks, train both locked drafts and return validation observations. The official benchmark selects the final architecture. |

The agent keeps the independent backup on abstention, an unsupported citation, a duplicate, an incomplete decision, a failed probe or a reviewer veto. At a plateau it requires an observation from the last pair with both validation gains available. It rules out any correction already tried in this session. The reviewer sees the proposed code and the current leader. Only the trusted local source generator can emit executable Python. Neither a paper summary nor a model response is interpolated into the code.

The probe checks model size, output shape and finite gradients. Residual branches must preserve the parent’s initial predictions. It perturbs the readout of a disposable copy to detect disconnected branches and rechecks family constraints while the correction is active. These probes use training inputs. They provide no performance estimate. The benchmark still enforces its CPU budget during actual training.

The original correction library remains available for older studies, including temporal and vision tasks. Two citation keys changed for those optional runs. Use `fedformer` for the temporal spectrum branch (previously `fourier`) and `resnet` for the vision feature shortcut (previously `residual`). The tabular Fourier feature key remains `fourier`.

| Family | Available corrections |
|---|---|
| DNN ranking | Feature crosses, shared slate context |
| Generative retrieval | Position attention over observed items, recurrent session state |
| Sets | Multiple symmetric statistics, pairwise relations |
| Small language models | Relative position attention, multiscale byte convolutions |
| Temporal | Complex frequency features, multiscale time convolutions |
| Tabular | Fourier features, conditional feature modulation |
| Vision | Residual convolutions, channel recalibration, partial convolution on masked inputs |

## Connect a researcher

Use one fresh model context per callback. Each receives a JSON-serializable packet containing its instructions and returns a parsed JSON object. A completed opening intervention with `grounded_open` uses four calls for recall, reflection, adaptation and filtering. A comparative review adds a fifth call. These calls consume no extra training slots. The library requires no provider credentials.

```python
from core.memory.research import ResearchMemory
from examples.researchers.agent_run import DATA, burst_tasks, run


def experiment(task_id, read_json, decide_json, independent_pair):
    memory = ResearchMemory(DATA, reader=read_json)
    return run(
        task_id,
        policy="5",
        memory=memory,
        decide=decide_json,
        draft=independent_pair,
    )


def evaluate(read_json, decide_json, independent_pair):
    return {
        task_id: experiment(task_id, read_json, decide_json, independent_pair)
        for task_id in burst_tasks()
    }
```

For ranked openings use the [ranked callback formats](#rank-variants-against-the-opening-backup). The following formats describe the other policies. The reader sees a source catalog on recall, then only the selected evidence on reflection. The [memory API](../research_memory/README.md) is unchanged. **For existing agent callbacks**, replace the `design` handler with `adapt` and add a `filter` handler. Dispatch on `packet["stage"]`.

- **`adapt`**. For the default three-way comparison, return `anchor`, `gap`, `direct` and `residual` or abstain with `{}`. Each of the two specifications contains `card`, `block`, `head`, `prediction`, `failure` and three adaptation fields. Set `target` to `fixed_lead` or `replaceable_backup`, `intent` to `strengthen`, `complement` or `challenge`, and `change` to a concrete explanation of the modification. For a single candidate, put those three fields at the top level alongside the other fields requested by its prompt.
- **`filter`**. Inspect each candidate's `plan`, `grounding` and compiled `source`. Return exactly the mode keys in `packet["candidates"]` (`direct`, `residual` or both). Each needs the JSON booleans `task_fit`, `plan_fit`, `mechanism_fit` and a specific `reason`. Every check must pass for every mode.
- **`review`**. For the three-way comparison, return `order`, `margin`, `grades` and `reason`. Each grade requires the JSON booleans `complete`, `transfer`, `edge` and `unique`, with a specific `reason`. See the [prompts and checks](selection.py).

For the fault-counting example, this filter response keeps the independent backup.

```json
{
  "direct": {
    "task_fit": false,
    "plan_fit": true,
    "mechanism_fit": true,
    "reason": "Pairwise distances challenge the lead's equal weights, but downweighting clustered sensors would miss faults that the count must include."
  }
}
```

The trusted `draft(task_id, released)` callback returns two dictionaries, each with `idea`, `hypothesis` and complete reviewed `source` defining `build(task)`. Its history starts with trial 2 and includes previous edits with their validation score or `None`. Omitting `draft` uses the bundled Ada pair adapter. For a matched comparison, use exactly the same independent callback in every arm.

Explicit policies 1 (independent), 4 (opening) and 6 (opening and stalls) remain available for earlier experiments. The default run uses only policy 5. Pass `tournament=False` to `run` for the single-challenger policy, or `specialize=False` for the earlier fixed correction library. All memory-assisted modes now use the same citation checks. Use the original study checkout for exact historical replay. The lower-level `agent.propose_pair` preserves its earlier defaults. Supply both `specialize=True` and `tournament=True` to use the three-way selector there.

The returned session contains a validation lock. Freeze all comparison arms before any private refits. Follow the [blind evaluation guide](../../docs/evaluation.md). Run the local operator only with trusted, reviewed draft generators. For untrusted participants, use separate environments and follow the [security guidance](../../SECURITY.md).
