# Resilience under changing conditions

**Where should an agent spend its one helper call when the environment changes?** A harness must make a tool decision and prepare two plans for the same request. The first reserves resources under the initial configuration. The second dispatches the work after updates arrive. To earn a point, the decision and both plans must be correct.

Resilience is the default OSS difficulty. It reuses the [six tasks and 240 public requests](../README.md) from BFCL, API-Bank and When2Call. Instinct generates the gateway states and update feeds. The scores are specific to Instinct. The harness never executes an external operation.

## Replay locally

Use Python 3.12 or newer in the checkout or [benchmark kit](../../../../docs/kit.md). No network, credentials or extra packages are needed for replay.

```bash
python -m benchmark.harnesses replay --track oss
python -m benchmark.harnesses.oss.resilience.report
python -m benchmark.harnesses headroom
python -m benchmark.harnesses replay --difficulty hard
python -m benchmark.harnesses replay --difficulty standard
```

## What changed

The [Hard setting](../hard/README.md) already requires a source decision and a two-field plan. Here the harness must also process an out-of-order update feed. It applies posted changes in revision order, ignores pending changes and keeps unaffected settings. A later update supersedes an earlier value for the same key. The final configuration can change one or both fields of the correct plan. Some changes leave the correct plan intact.

| Task | What changes before dispatch | What the harness must recompute |
|---|---|---|
| BFCL arguments | A wire layout changes field tags, byte sizes, alignments and the header. | The ordered tags of supplied arguments and the final aligned packet size. |
| BFCL router | A delayed provider recovers while queues and prices change elsewhere. | The lowest-cost eligible provider and a backup in another zone. |
| BFCL parallel | Two execution lanes change availability and rates. Per-call overhead changes too. | The lane for every call in submitted order and the time of the last completion. |
| BFCL relevance | The clock advances, one workspace renews and another expires. | Eligible workspace IDs and available quota after posted ledger adjustments. |
| API-Bank dialogue | A session receives new settings while the remaining time changes. | The effective region and timeout after resets and the deadline cap. |
| When2Call clarification | Time advances and service desks change hours and queue times. | The earliest desk for the chosen action and the wait until service. |

The workload comes from the model’s proposed decision. For example, a parallel workload contains the number of supplied argument keys for each call. The second model sees that workload, the original state and the update stream. It receives neither the reference decision nor feedback about whether the first plan was correct. Each proposal is computed before applying a helper. This lets every policy use identical model responses for a given prompt pair.

### Worked example from training

In `parallel_multiple_133`, the two calls have four and two arguments. Each goes to the lane that would finish it first. Its completion time is the lane’s ready time plus the overhead plus the argument count times the lane rate.

| Phase | Lane ready times | Lane rates | Overhead | Correct lanes | Last completion |
|---|---|---|---:|---|---:|
| Reservation | 11, 11, 0 | 5, 8, 6 | 3 | 3, 1 | 27 |
| Dispatch | 19, 5, 0 | 9, 6, 6 | 6 | 3, 2 | 30 |

The update feed contains overhead 16 at revision 9, overhead 6 at revision 12 and a pending value of 31 at revision 13. The harness must use 6. At dispatch the first call finishes on lane 3 at time 30. The second now finishes on lane 2 at time 23, so the overall completion time is 30.

The general prompt returned the correct reservation but proposed lanes 3 and 1 with completion time 40 at dispatch. A single helper cannot fix both errors. The third prompt got dispatch right and missed only the reservation lanes. Spending the helper on the reservation assignment fixes that pair of proposals. This is why the prompt and the helper policy matter together.

## Results with GPT-6 Luna low

On the same 94 held-out requests, the unoptimized score fell from **73.77%** on Hard to **40.76%** on Resilience. Among the 81 requests where the unoptimized tool decision was correct, updates changed the correct plan on 79. Parallel scheduling was the hardest job. The unoptimized harness solved none of its 16 examples, while both optimizers found policies that solved some.

| Held-out harness | Requests | Unoptimized | GEPA | Supervised Harness² |
|---|---:|---:|---:|---:|
| BFCL arguments | 16 | 62.50% | 70.83% | **79.17%** |
| BFCL router | 20 | 30.00% | 31.67% | **35.00%** |
| BFCL parallel | 16 | 0.00% | 10.42% | **20.83%** |
| BFCL relevance | 16 | 56.25% | 50.00% | **68.75%** |
| API-Bank dialogue | 8 | 62.50% | 62.50% | 62.50% |
| When2Call clarification | 18 | 33.33% | **53.70%** | 50.00% |
| **Equal-weight mean** | **94** | **40.76%** | **46.52%** | **52.71%** |

### What helped?

| Evaluation | Unoptimized | GEPA | Supervised Harness² |
|---|---:|---:|---:|
| Hard, one plan with the original fitted policies | 73.77% | 74.04% | 76.31% |
| Resilience, reuse those policies without refitting | 40.76% | 43.80% | 41.91% |
| Resilience, refitted prompts with the helper disabled | 40.76% | 42.50% | 41.88% |
| Resilience, refitted prompts and helper policies | 40.76% | 46.52% | 52.71% |

**Helper use accounted for most of the difference.** With the selected prompts alone, GEPA led by 0.62 points. With the helper enabled, supervised Harness² led by 6.19 points. Across 282 request and seed combinations per method, Harness² used the helper 248 times and turned 32 failures into successes. Of those, 27 came from fixing dispatch. GEPA used it 102 times and fixed 12 failures, nine at dispatch. For example, on `parallel_20` both methods at seed 17 kept the correct lane assignments and repaired dispatch time from 34 to 31.

The lead varied by seed. GEPA scored 51.64%, 43.33% and 44.58% in seed order. Harness² scored 50.51%, 53.75% and 53.87%. Counting each request once and summing wins over seeds, 18 favored Harness², eight favored GEPA and 68 tied. The small sample and shared responses limit how far this ranking generalizes.

We reused all 720 Hard responses for reservation and collected 720 new follow-ups from GPT-6 Luna at low effort. All 36 fits using only the 438 training and development follow-ups reproduced exactly after adding the 282 test replies. GEPA used 3,316 fitting executions and Harness² used 3,444. All 720 new plans passed the JSON shape checks after decoding. Restricting the test to the 93 requests with well-formed proposals at both stages for all prompts gave 41.09%, 46.07% and 52.54% respectively.

## How to interpret the comparison

* **One optimization task per harness.** The [catalog](tasks.py) pairs each of three original prompts with corresponding [follow-up instructions](protocol.py). The optimizer chooses one prompt pair and one of ten helper policies. A frozen choice runs unchanged on every test request for that job.
* **A shared tool budget.** Unoptimized submits both model plans directly. Four rules choose a specific phase and field to recompute. Two choose a field based on a validity check within a fixed phase. Three compare the plans using constraint violations, confidence or whether a field changed. A [local helper](../hard/helpers.py) can replace just one field of one plan. It cannot change the source decision or inspect the reference. [Inspect the actual plans](#fit-and-inspect) to see where it was spent.
* **Exact scoring.** The [grader](suite.py) checks the source decision once and computes both [reference plans](../hard/contracts.py) from that accepted decision. A correct decision with either plan wrong earns zero. The [same shape-aware decoder](../hard/decoding.py) handles harmless JSON wrappers before any policy runs. Ambiguous values stay unresolved. No response is removed from the primary score.
* **Controls.** The diagnostic scores the selected prompts without a helper. It also transfers the previous Hard policies unchanged to reservation and submits their paired follow-up plans directly, without refitting. This comparison holds the new two-plan objective fixed. The separate Hard replay scores just the first plan and decision. A sensitivity check retains only requests with well-formed proposals from all three prompt pairs.
* **Fitting.** [GEPA and supervised Harness²](../../README.md#what-was-optimized) share the existing deterministic editor, 94 training and 52 development requests, and a cap of 192 executions per task and seed. Each execution may use both cached proposals. We average correctness over the test requests within a task, then optimizer seeds 17, 41 and 73, then the six tasks equally. The three seeds share the same 94 test requests and model outputs.
* **Limitations.** These are small public panels. Multiple requests share a model session and errors may be correlated. The initial requests have appeared in earlier studies. The new measurements test planning under configuration changes on those same requests. They do not estimate generalization to unseen source datasets.

[Study commitments](study.json) · [Initial responses](../hard/luna-low.json) · [Follow-up responses](luna-low.json) · [Fitted policies and learning curves](results/plan.json) · [Source licenses](../../../../THIRD_PARTY.md#harness-optimization)

## Fit and inspect

Use Python 3.12 with Git and the pinned optimizer dependencies to run both researchers. Use a fresh output directory. The `inspect` command prints test labels and should stay outside tuning.

```bash
python -m pip install -r benchmark/harness/requirements.txt
work=$(mktemp -d)
python -m benchmark.harnesses run --track oss --out "$work/study" --workers 3
python -m benchmark.harnesses show --task bfcl-parallel
python -m benchmark.harnesses inspect --task bfcl-parallel --episode parallel_20 --seed 17
python -m benchmark.harnesses export --task bfcl-parallel --method harness2 --seed 17
```

## Collect new responses

Use a new folder. To replace the first model pass, first [collect a Hard cache](../hard/README.md#collect-new-responses). Otherwise the following commands use the published first pass.

```bash
work=$(mktemp -d)
python -m benchmark.harnesses.oss.resilience.protocol export --out "$work/packets"
```

Give the model only the files in one prompt and group folder per independent session. For each of `p0`, `p1` and `p2`, run one session on the 17 numbered files under `fit` and a separate one on the 11 under `test`. Keep file order. Exclude the checkout, other packets, labels, external services, calculators and feedback. Save the raw JSON arrays, one per line, in `$work/packets/p0/fit.jsonl` and `$work/packets/p0/test.jsonl`, then repeat for `p1` and `p2`. Expect 146 fit replies and 94 test replies per prompt. Preserve nonconsecutive IDs and mistakes.

```bash
python -m benchmark.harnesses.oss.resilience.protocol collect --responses "$work/packets" \
  --model gpt-6-luna --effort low --out "$work/followups.json"
python -m benchmark.harnesses run --track oss --cache "$work/followups.json" --out "$work/new"
python -m benchmark.harnesses replay --folder "$work/new" --cache "$work/followups.json"
```

Use the actual model and reasoning settings for the run. These metadata are caller-supplied. If using a custom first pass, append `--initial-cache /path/to/first.json` to **all four** commands, including packet export. The collector checks coverage, order and confidence. The response cache and frozen plan are bound to the exact first pass and update packets.
