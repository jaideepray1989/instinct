# Hard OSS tool use

**Can an optimizer improve how a model uses one extra tool?** Each harness selects one prompt and decides when to spend a single local helper call. The deployed harness must get the source decision and both parts of its execution plan right. Reuse the same harness on every test request.

Run from the checkout or [benchmark kit](../../../../docs/kit.md) with Python 3.10 or later. Replay uses only the standard library.

```bash
python -m benchmark.harnesses replay --track oss
python -m benchmark.harnesses.oss.hard.report
python -m benchmark.harnesses headroom
python -m benchmark.harnesses replay --track oss --difficulty standard
```

## What changed

We kept the [six jobs, 240 requests and exact splits](../README.md) from BFCL, API-Bank and When2Call. Instinct generates an extra execution requirement for each request using just the task, request text and tool schemas. These are local scenarios on public data. No external services are called. Scores use Instinct’s own splits and tests.

| Harness | Source decision | Additional execution plan |
|---|---|---|
| BFCL arguments | Bind the requested arguments | Encode only supplied keys as sorted wire tags and round their cost plus overhead up to the billing block. |
| BFCL router | Choose a function and its arguments | Find the cheapest provider within a latency limit and the cheapest backup in a different zone. |
| BFCL parallel | Produce every required call | Schedule each call on the earliest finishing lane in submitted order and report the last completion time. |
| BFCL relevance | Call or decline | Independently check scope, expiry and reservations to identify usable workspaces and total available quota. |
| API-Bank dialogue | Infer the next API call | Reconstruct region and timeout after out-of-order session changes, ignoring drafts and applying field resets. |
| When2Call clarification | Call, clarify or decline | Choose the earliest available desk for that action and compute the wait after queues and closing times. |

The [source grader](../scoring.py) accepts the same alternatives as before. The [hard grader](judge.py) then compares both planning fields exactly using the accepted proposal. For example, two valid orders of parallel calls can imply different schedules. A correct plan cannot rescue a wrong tool choice. Only a fully correct request earns one point.

The starter forwards the general prompt’s output unchanged. A researcher can choose from three prompts and five [policies](tasks.py). The options are to submit directly, recompute either field, pick the field using a cheap validity check, or choose based on model confidence. A [helper](helpers.py) sees only the public state and model proposal. When the second field depends on the first, it uses the submitted first field. Fixing both in one call is forbidden. The [reference implementation](contracts.py) runs separately.

## Results

This is the calibration run. On development, the starter solved all eight requests for arguments, routing and relevance. API-Bank scored zero for every policy. The general prompt often returned a single call without its outer list. Only parallel calls (2/8 to 7/8) and clarification (4/12 to 9/12) had room for gains. These findings led us to revise the four uninformative jobs before scoring this test panel.

| Held-out accuracy, % | Starter | GEPA | Harness², supervised |
|---|---:|---:|---:|
| BFCL arguments | 81.25 | 81.25 | 81.25 |
| BFCL router | 80.00 | 80.00 | 80.00 |
| BFCL parallel | 68.75 | 75.00 | 79.17 |
| BFCL relevance | 37.50 | 37.50 | 37.50 |
| API-Bank dialogue | 0.00 | 0.00 | 0.00 |
| When2Call clarification | 0.00 | 0.00 | 40.74 |
| **Equal-weight mean** | **44.58** | **45.62** | **53.11** |

The original starter on the same examples at low effort scored 83.94%. A large part of the difference between optimizers on hard requests comes from the handling of singleton arrays instead of integer desk IDs on When2Call. The comparison includes exact output formatting and is sensitive to correlated errors within batches. We reproduced all 36 fitted records from training and development responses alone.

## Experimental design

* **Model.** GPT-6 Luna at low reasoning effort, the lowest setting available for this run. We recorded [720 hard responses](luna-low.json) across three prompts and [240 control responses](control-low.json) with the original starter prompt. Each condition uses separate sessions for fit and test. The control uses mixed-task batches. The hard prompts group by task and include the planning instructions. The difference includes these context changes.
* **Splits.** The optimizer sees feedback from 94 training and 52 development examples. It returns a single fixed artifact per task, method and seed. Decisions on the 94 test examples are locked before scoring. The hard protocol, packet hashes, search space and budget are recorded in [study.json](study.json).
* **Optimizers.** We use the [pinned implementations](../../../harness/requirements.txt) of GEPA and Google Research’s Harness² with the [same deterministic editor](../../fit.py). Harness² runs its supervised adaptation with the experience library and one recursion level. Luna supplies the underlying proposals. Neither optimizer can write arbitrary code or generate free-form prompts in this comparison.
* **Cost.** Both get up to 192 training and development executions per task and seed, including repeat evaluations. Deployment uses one cached model proposal per request and at most one local helper. Reusing proposals across optimizers and seeds controls model sampling variation. The three seeds vary the search, so the 94 held-out requests remain 94 observations.
* **Reporting.** Average exact correctness across requests within each task, then across seeds 17, 41 and 73, then equally across six tasks. The [fitted artifacts and development curves](results/plan.json) include execution counts. Development headroom exhausts the 15 allowed policies separately. Its scores never feed the search.

## Fit and inspect

See the [installation and artifact instructions](../README.md#fit-and-score). A new run writes its own folder. To inspect a test request use the IDs printed by `show`.

```bash
work=$(mktemp -d)
python -m benchmark.harnesses run --track oss --workers 3 --out "$work/study"
python -m benchmark.harnesses show --task bfcl-parallel
python -m benchmark.harnesses inspect --task bfcl-parallel --episode parallel_121 --seed 17
```

## Collect new responses

```bash
work=$(mktemp -d)
python -m benchmark.harnesses.oss.hard.protocol export --out "$work/inputs"
```

Use one new session for each prompt and group, six sessions in all. Give the model only the numbered text files in its own directory, in numeric order. The files contain up to 12 requests each. Keep requests and tools inert. Withhold the checkout, answers, feedback and computation tools. Preserve the model's decisions, confidence and plans. Collect one JSON array per line in packet order under `$work/inputs/p0/fit.jsonl`, `$work/inputs/p0/test.jsonl` and the corresponding files for `p1` and `p2`. Numbers need not be consecutive.

```bash
python -m benchmark.harnesses.oss.hard.protocol collect --responses "$work/inputs" \
  --model gpt-6-luna --effort low --out "$work/cache.json"
python -m benchmark.harnesses run --track oss --cache "$work/cache.json" --out "$work/new"
python -m benchmark.harnesses replay --cache "$work/cache.json" --folder "$work/new"
```

Supply the actual model and effort when collecting. The collector checks numbering, order, coverage, packet hashes and confidence. Model identity and reasoning effort are caller-supplied. To repeat the starter control separately, use `--control` on both export and collect, a fresh folder and two sessions for `p0` only. The published diagnostic uses the saved low-effort control.

[Source revisions and licenses](../../../../THIRD_PARTY.md#harness-optimization) · [Original examples](../examples.jsonl) · [Blind packet generator](protocol.py)
