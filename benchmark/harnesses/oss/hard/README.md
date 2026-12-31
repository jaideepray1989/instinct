# Hard OSS tool use

Use `--difficulty hard` to run this single-plan study. [Resilience](../resilience/README.md) is the current default.

**Can an optimizer improve how a model uses one extra tool?** Each harness selects one prompt and decides when to spend a single local helper call. The deployed harness must get the source decision and both parts of its execution plan right. Reuse the same harness on every test request.

Run from the checkout or [benchmark kit](../../../../docs/kit.md) with Python 3.12 or later. Replay uses only the standard library.

```bash
python -m benchmark.harnesses replay --track oss --difficulty hard
python -m benchmark.harnesses.oss.hard.report
python -m benchmark.harnesses headroom --difficulty hard
python -m benchmark.harnesses replay --track oss --difficulty standard
```

## What changed

We kept the [six jobs, 240 requests and exact splits](../README.md) from BFCL, API-Bank and When2Call. Instinct generates an extra execution requirement for each request using just the task, request text and tool schemas. These are local scenarios on public data. No external services are called. Scores use Instinct’s own splits and tests.

| Harness | Source decision | Additional execution plan |
|---|---|---|
| BFCL arguments | Bind the requested arguments | Encode only supplied keys as sorted wire tags and compute the final packet size after aligning each field, then round to the required block size. |
| BFCL router | Choose a function and its arguments | Include queue time in latency, apply each provider’s included-key allowance and choose the cheapest eligible primary and cross-zone backup. |
| BFCL parallel | Produce every required call | Schedule each call on the earliest finishing lane in submitted order and report the last completion time. |
| BFCL relevance | Call or decline | Reconcile signed ledger adjustments, ignore pending entries and check scope, expiry and reservations to report eligible IDs and their remaining quota. |
| API-Bank dialogue | Infer the next API call | Apply committed session changes in order, honor resets and cap the timeout at the remaining deadline. Return the effective region and timeout. |
| When2Call clarification | Call, clarify or decline | Choose the earliest available desk for that action and compute the wait after queues and closing times. |

The [source grader](../scoring.py) accepts the same alternatives as before. The [hard grader](judge.py) then compares both planning fields exactly using the accepted proposal. For example, two valid orders of parallel calls can imply different schedules. A correct plan cannot rescue a wrong tool choice. Only a fully correct request earns one point.

**Unoptimized** runs the general prompt and returns its decoded proposal without a helper. Researchers select one of three prompts and one of five [policies](tasks.py). A policy can submit directly, recompute either field, choose a field using a local validity check, or choose using model confidence. A [helper](helpers.py) sees only the public state and model proposal. If the second field depends on the first, it uses the submitted first field. The [grader](contracts.py) computes the reference independently.

## Results with Luna low

**Supervised Harness² averaged 76.31%, GEPA 74.04% and Unoptimized 73.77%.** We refitted both optimizers after adding the same JSON decoder to all three arms. We held the 720 raw Luna responses fixed. This isolates the effect of the decoder and the policies selected during search. It does not measure variation across model generations.

| Held-out accuracy, % | Test requests | Unoptimized | GEPA | Harness², supervised |
|---|---:|---:|---:|---:|
| BFCL arguments | 16 | 87.50 | 87.50 | 87.50 |
| BFCL router | 20 | 60.00 | 75.00 | 75.00 |
| BFCL parallel | 16 | 68.75 | 75.00 | 79.17 |
| BFCL relevance | 16 | 100.00 | 85.42 | 87.50 |
| API-Bank dialogue | 8 | 87.50 | 75.00 | 75.00 |
| When2Call clarification | 18 | 38.89 | 46.30 | 53.70 |
| **Equal-weight mean** | **94** | **73.77** | **74.04** | **76.31** |
| **Change from Unoptimized, points** | | — | **+0.26** | **+2.54** |

Differences use unrounded scores. Harness² led GEPA by **2.28 points**, ahead on three tasks and tied on three. Summing paired correctness over the three seeds for each request, 11 favored Harness², nine favored GEPA and 74 tied. The small panels and shared responses limit how far we can generalize this result.

| Optimizer seed | GEPA | Harness² |
|---|---:|---:|
| 17 | 73.96 | 75.00 |
| 41 | 72.11 | 77.08 |
| 73 | 76.04 | 76.85 |

### What the optimizers changed

The helpers account for much of the improvement. Scoring the selected prompts before the helper runs gives **69.80%** for GEPA and **65.01%** for Harness². Allowing the selected tool policies raises those scores by **4.24** and **11.30** points respectively. Source decisions alone score 87.88% for GEPA and 86.81% for Harness². The stronger result for Harness² comes from execution planning.

For example, on BFCL router request `multiple_31` at seed 17, all three harnesses chose the rectangle function and supplied the right dimensions. The unoptimized proposal picked provider 3 and backup 1. GEPA used the same prompt and spent its helper call on finding the cheapest backup in another zone. Provider 5 cost 13, compared with 25 for provider 1. Harness² picked a different prompt that already proposed provider 5, then verified the backup. Both scored a point. The [inspection commands](#fit-and-inspect) reproduce the traces.

## JSON decoding and comparison with the previous run

The [decoder](decoding.py) runs when loading the raw cache, before search, helper selection or scoring. It sees only the public task type and the response. It never reads reference answers, split assignments or gateway state. Both the unoptimized and optimized policies receive the same representation. The exact [joint grader](judge.py) is unchanged.

Of 720 replies, **129** had an unambiguous structural repair.

* **97** wrapped scalar IDs in one-element arrays. A proposed desk and wait of `[[2],14]` becomes `[2,14]`. Lists of tags, lanes and workspaces stay lists, even for one item.
* **20** wrapped a whole plan, such as `[[6,4]]` instead of `[6,4]`. The policy can now call its helper on that pair.
* **12** supplied an explicit When2Call `call` action, a single extra tool payload and a plan. Only the action and plan are required. The decoder retains both and ignores that redundant payload.

The decoder leaves competing values such as `[[3,1],13]` untouched. It never picks between IDs, converts types, fills missing arguments or corrects arithmetic. There were 28 such ambiguous plans in fitting and one in testing. All remain in the primary score. Restricting the comparison to the 93 test requests with well-formed plans from all three prompts gives **74.15%** for Unoptimized, **73.84%** for GEPA and **76.51%** for Harness².

| Same test requests, % | Unoptimized | GEPA | Harness² |
|---|---:|---:|---:|
| [Previous run before decoding](https://github.com/jaideepray1989/instinct/tree/2a19baa5cf630273c8890f29301e842ede321f93/benchmark/harnesses/oss/hard) | 67.29 | 53.82 | 61.65 |
| Previous fitted policies with the new decoder | 73.77 | 75.39 | 77.55 |
| **New optimization with the decoder throughout** | **73.77** | **74.04** | **76.31** |

The previous policies scored slightly higher with the decoder than the newly fitted policies. Refitting changed 9 of 36 policies. The large jump from the previous run comes mainly from fixing how responses enter the harness. These public examples were used to diagnose the issue, so this is a paired rerun on a known test panel.

To compare the old and new policies in a Git checkout containing the previous commit, run the following commands. The diagnostic verifies the old plan’s hash before applying it.

```bash
work=$(mktemp -d)
git show 2a19baa5cf630273c8890f29301e842ede321f93:benchmark/harnesses/oss/hard/results/plan.json > "$work/previous.json"
python -m benchmark.harnesses.oss.hard.report --previous-plan "$work/previous.json"
```

## Development headroom

| Development | Unoptimized | Best of 15 | Distinct patterns of correct answers |
|---|---:|---:|---:|
| BFCL arguments | 7/8 | 8/8 | 2 |
| BFCL router | 6/8 | 8/8 | 5 |
| BFCL parallel | 2/8 | 7/8 | 6 |
| BFCL relevance | 7/8 | 8/8 | 3 |
| API-Bank dialogue | 5/8 | 7/8 | 4 |
| When2Call clarification | 6/12 | 9/12 | 4 |

All six harnesses can improve. The development mean rose from **64.58%** to **84.26%** with GEPA and **89.58%** with supervised Harness². Exhaustively choosing the best development policy per task yields **91.67%**. Development informed the [original calibration](https://github.com/jaideepray1989/instinct/tree/c852d217a1d8aa0d915d975edf12387ead09d4a5/benchmark/harnesses/oss/hard). That process retained 264 responses for unchanged parallel and clarification packets and collected 456 for the other four jobs. All 720 were reused here.

## Experimental design

* **Model.** GPT-6 Luna at low reasoning effort, the lowest setting available for this run. We recorded [720 hard responses](luna-low.json) across three prompts and [240 control responses](control-low.json) with the original unoptimized prompt. Each condition uses separate sessions for fit and test. The control uses mixed-task batches. The hard prompts group by task and include the planning instructions. The difference includes these context changes.
* **Splits.** The optimizer sees feedback from 94 training and 52 development examples. It returns a single fixed artifact per task, method and seed. Decisions on the 94 test examples are locked before scoring. The hard protocol, packet hashes, search space and budget are recorded in [study.json](study.json).
* **Optimizers.** We use the [pinned implementations](../../../harness/requirements.txt) of GEPA and Google Research’s Harness² with the [same deterministic editor](../../fit.py). Harness² runs its supervised adaptation with the experience library and one recursion level. Luna supplies the underlying proposals. Neither optimizer can write arbitrary code or generate free-form prompts in this comparison.
* **Cost.** Both get up to 192 training and development executions per task and seed, including repeat evaluations. GEPA used 3,300 of 3,456 available executions. Harness² used 3,396. Deployment uses one cached model proposal per request and at most one local helper. Reusing proposals across optimizers and seeds controls model sampling variation. The three seeds vary the search, so the 94 held-out requests remain 94 observations.
* **Reporting.** Average exact correctness across requests within each task, then across seeds 17, 41 and 73, then equally across six tasks. The [fitted artifacts and development curves](results/plan.json) include execution counts. Development headroom exhausts the 15 allowed policies separately. Its scores never feed the search. We fitted the 36 runs with the 146 training and development responses per prompt, then verified that all artifacts, cost ledgers and development curves matched a fresh optimization using the full cache.

## Fit and inspect

See the [installation and artifact instructions](../README.md#fit-and-score). A new run writes its own folder. To inspect a test request use the IDs printed by `show`. When the decoder changes a response, `inspect` shows its original JSON, the edits and the execution trace.

```bash
work=$(mktemp -d)
python -m benchmark.harnesses run --track oss --difficulty hard --workers 3 --out "$work/study"
python -m benchmark.harnesses show --difficulty hard --task bfcl-parallel
python -m benchmark.harnesses inspect --difficulty hard --task bfcl-router --episode multiple_31 --seed 17
python -m benchmark.harnesses inspect --difficulty hard --task bfcl-parallel --episode parallel_multiple_36 --seed 17
python -m benchmark.harnesses inspect --difficulty hard --task when2call-clarify \
  --episode 3af9f4e6-38be-4571-b74f-d626def4742e --seed 17
```

## Collect new responses

```bash
work=$(mktemp -d)
python -m benchmark.harnesses.oss.hard.protocol export --out "$work/inputs"
```

Use one new session for each prompt and group, six sessions in all. Give the model only the numbered text files in its own directory, in numeric order. The files contain up to 12 requests each. For a fresh run use all the files. The published run collected the four revised jobs separately from the two retained jobs as described above. Keep requests and tools inert. Withhold the checkout, answers, feedback and computation tools. Preserve the model's decisions, confidence and plans. Collect one JSON array per line in packet order under `$work/inputs/p0/fit.jsonl`, `$work/inputs/p0/test.jsonl` and the corresponding files for `p1` and `p2`. Numbers need not be consecutive.

```bash
python -m benchmark.harnesses.oss.hard.protocol collect --responses "$work/inputs" \
  --model gpt-6-luna --effort low --out "$work/cache.json"
python -m benchmark.harnesses run --track oss --difficulty hard --cache "$work/cache.json" --out "$work/new"
python -m benchmark.harnesses replay --difficulty hard --cache "$work/cache.json" --folder "$work/new"
```

Supply the actual model and effort when collecting. The collector checks numbering, order, coverage, packet hashes and confidence. Model identity and reasoning effort are caller-supplied. To repeat the unoptimized control separately, use `--control` on both export and collect, a fresh folder and two sessions for `p0` only. The published diagnostic uses the saved low-effort control.

[Source revisions and licenses](../../../../THIRD_PARTY.md#harness-optimization) · [Original examples](../examples.jsonl) · [Blind packet generator](protocol.py)
