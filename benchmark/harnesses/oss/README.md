# OSS tool-use harnesses

**Six optimization tasks, 240 examples.** The researcher improves a prompt and an executable tool policy for each job. It returns one harness that runs unchanged on that job’s held-out requests. The evaluator compares structured proposals with reference answers offline. It never calls a live API, executes a proposed function or sends a message.

The [architecture track](../README.md#architecture-research) has six separate jobs. Run these commands from the repository root or [benchmark kit](../../../docs/kit.md) with Python 3.12 or newer. Replay requires only the standard library.

```bash
python -m benchmark.harnesses list --track oss
python -m benchmark.harnesses show --task bfcl-parallel
python -m benchmark.harnesses replay --track oss
python -m benchmark.harnesses headroom
```

| Task | Decision the harness controls | Train | Dev | Test |
|---|---|---:|---:|---:|
| `bfcl-arguments` | Bind values to the correct fields and handle optional parameters. | 16 | 8 | 16 |
| `bfcl-router` | Pick a tool from a menu of distractors and supply all arguments. | 20 | 8 | 20 |
| `bfcl-parallel` | Produce the full batch, including repeated uses of the same tool. | 16 | 8 | 16 |
| `bfcl-relevance` | Decide whether to call or decline when one tool is offered. | 16 | 8 | 16 |
| `api-bank-dialogue` | Infer the next request from a conversation and the API contracts. | 8 | 8 | 8 |
| `when2call-clarify` | Call, ask for missing information or decline an unsupported request. | 18 | 12 | 18 |
| **Total** | | **94** | **52** | **94** |

## Choose a difficulty

**[Resilience](resilience/README.md) is the default.** The harness must make a correct decision and produce two valid plans for the same request, one at reservation and another at dispatch after a configuration change. It has two model proposals and one shared helper call.

**[Hard](hard/README.md)** adds a single two-part execution plan to each decision. The optimizer can change the prompt and choose how to spend one local helper call. The [hard run](hard/README.md) uses GPT-6 Luna at low effort. Its matched control runs the unoptimized harness on the original requests at low effort.

**Standard** reproduces the earlier medium-effort study below. Append `--difficulty standard` to any OSS harness command to use that prompt bank, cache and scorer. All three settings share all six jobs and 240 source rows. Their scores measure different objectives.

```bash
python -m benchmark.harnesses replay --track oss --difficulty hard
python -m benchmark.harnesses replay --track oss --difficulty standard
python -m benchmark.harnesses headroom --difficulty standard
```

## Standard results with GPT-6 Luna

| Held-out accuracy, % | Unoptimized | GEPA | Harness², supervised |
|---|---:|---:|---:|
| BFCL arguments | 87.50 | 87.50 | 87.50 |
| BFCL router | 95.00 | 95.00 | 95.00 |
| BFCL parallel | 93.75 | 93.75 | 93.75 |
| BFCL relevance | 100.00 | 100.00 | 100.00 |
| API-Bank dialogue | 100.00 | 100.00 | 100.00 |
| When2Call clarification | 66.67 | 59.26 | 66.67 |
| **Equal-weight mean** | **90.49** | **89.25** | **90.49** |

**Only When2Call had room for a development improvement.** The unoptimized harness already solved all eight development examples in each BFCL task. All 18 API-Bank policies got the same six out of eight. On When2Call the best available policy reached 9/12 versus 8/12 for the unoptimized harness. Both optimizers kept the original prompt and tool policy on the other five tasks. These small panels are useful for checking tool behavior. With this model and policy space, the results provide little evidence for ranking optimizers.

`headroom` exhaustively compares edits on development examples and counts the distinct patterns of right and wrong answers. It runs separately from optimization, never uses test scores and supplies no proposals to the optimizers.

### Inspect a decision

```bash
python -m benchmark.harnesses inspect --difficulty standard --task when2call-clarify \
  --episode 3af9f4e6-38be-4571-b74f-d626def4742e --seed 17
```

The user asks for the temperature in Berkeley. The only weather tool needs coordinates. At seed 17 both optimizers picked a prompt that suggested calling the tool with confidence 2 out of 3. GEPA submitted that action. Harness² added a rule to ask for clarification on uncertain calls, matching the reference. You can also inspect a complete parallel call batch with `--difficulty standard --task bfcl-parallel --episode parallel_121`.

[Recorded responses](luna.json) · [Fitted harnesses and learning curves](results/plan.json) · [Tool policies](policies.py) · [Scoring code](scoring.py)

## Fit and score

These examples use Resilience. Include `--difficulty hard` or `--difficulty standard` on every command for previous studies, including when loading a saved folder.

Use Python 3.12 with Git and the pinned optimizer dependencies. These jobs do not require PyTorch, a GPU, an API key or fresh training runs for the underlying model.

```bash
python -m pip install -r benchmark/harness/requirements.txt
work=$(mktemp -d)
python -m benchmark.harnesses run --track oss --out "$work/study" --workers 4
python -m benchmark.harnesses replay --folder "$work/study"
python -m benchmark.harnesses export --task bfcl-parallel --method gepa \
  --seed 17 --folder "$work/study" > "$work/harness.json"
python -m benchmark.harnesses score --task bfcl-parallel --candidate "$work/harness.json"
```

To fit only one job, replace `--track oss` with `--task bfcl-parallel`. To try another artifact, choose the exact `prompt` and `tools` strings listed by `show`. The `score` command uses test labels. Keep it outside the tuning loop. For a [custom optimizer](../README.md#implement-an-optimizer), import `Suite` and `CATALOG` from `benchmark.harnesses.oss.resilience.suite` (default), `benchmark.harnesses.oss.hard.suite` (hard) or `benchmark.harnesses.oss.suite` (standard) and use the same `research` callback.

### Standard search space and budget

* The [unoptimized harness](policies.py) uses the general prompt and forwards a single response. The researcher can select among three prompts and change validation, retry, routing, batching or voting rules. Each execution can consult up to three cached responses, once per prompt. A second opinion uses the next unused prompt in catalog order.
* [GEPA and supervised Harness²](../README.md#what-was-optimized) use the same training feedback and development split. Google Research’s Harness² schedule and experience library are adapted for training on labeled examples and selecting a frozen harness. A deterministic editor proposes changes. Luna provides the underlying responses.
* Each method has 192 train and development executions per harness per seed. Across seeds 17, 41 and 73, GEPA spent 3,300 executions and Harness² spent 3,444. Each had 3,456 available. All final policies in this run used one cached response per test example. Repeated seeds share the same underlying responses.
* Each test example earns 0 or 1. We average examples within each harness and seed, then seeds within the harness, then the six harnesses. The resulting percentages are **Instinct scores** on adapted subsets. Official upstream leaderboards use their own splits and evaluators.

### Standard grading

For BFCL, tool IDs are one-based positions in the displayed menu. We check the corresponding function name, required parameters and allowed values. An empty-string alternative marks an optional field that may be omitted. Strings ignore case and repeated whitespace. Lists preserve order. Integers are accepted for float targets, and booleans are distinct from integers. Parallel calls must match the exact reference count with a one-to-one matching in any order. Two identical predictions cannot cover different targets.

For API-Bank the evaluator parses the reference call as data and checks the next function and arguments, converting quoted reference integers according to the schema. For the two routing jobs it checks just the final action. A malformed decision gets no credit on its own. The retry policy can recover by consulting a second prompt. A malformed secondary proposal falls back to a valid primary. We retained all 14 wrong-format responses among the 720 recorded predictions.

## Inputs and reproducibility

The [example file](examples.jsonl) is also the selection manifest. It records the original source ID, harness, split, request, tool schemas and target. The first three BFCL jobs use V4 Simple Python, Multiple, Parallel and Parallel Multiple. The relevance job pairs 20 other Simple Python requests with 20 Irrelevance requests. API-Bank contributes one turn from each of 24 Level 1 dialogues. The When2Call sample balances three reference actions and uses distinct source requests. When2Call itself builds on BFCL V2 Live.

Instinct repartitions public evaluation data for local optimization. Each normalized request appears once. The panels are small curated samples and do not cover every upstream category. Public examples may be familiar to pretrained models. Keep the checkout on the evaluator side during blind work because it contains the answers.

The [source loader](sources.py) verifies all 11 pinned files by SHA-256 and reconstructs the published rows. To audit the data with network access, run the following command. Omit `--download` on subsequent offline checks.

```bash
work=$(mktemp -d)
python -m benchmark.harnesses.oss.sources --cache "$work/data" --download
```

[Source credits and changes](../../../THIRD_PARTY.md#harness-optimization) cover [BFCL](https://github.com/ShishirPatil/gorilla/tree/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard) under Apache 2.0, [API-Bank](https://huggingface.co/datasets/liminghao1630/API-Bank/tree/12e8158b7628c168f07e8f31fbbe3445e99f44cf) under MIT and [When2Call](https://huggingface.co/datasets/nvidia/When2Call/tree/0582f7749df63a96fdc3070932e83e72396ace53) under CC BY 4.0.

### Collect a new standard response cache

See the separate instructions for [Resilience](resilience/README.md#collect-new-responses) or [Hard](hard/README.md#collect-new-responses) for the two planning settings.

```bash
work=$(mktemp -d)
python -m benchmark.harnesses.oss.packets export --out "$work/inputs"
mkdir "$work/replies"
```

We used three GPT-6 Luna sessions at medium reasoning effort, one per prompt. Give each session only its 20 packets of 12 examples in order. Batches mix partitions but contain no labels, source IDs, split names or optimizer feedback. The model sees requests from several partitions together. The optimizer receives feedback only for training and development examples. Keep benchmark requests as inert text. Do not give the responding model access to external tools or the checkout.

Save the 240 JSON arrays for each prompt in order, one per line in `replies/p0.jsonl`, `replies/p1.jsonl` and `replies/p2.jsonl`. Set the model name and reasoning effort to match your run. These are caller-supplied metadata. The collector checks input hashes, numbering and confidence. The scorer accounts for malformed decisions.

```bash
python -m benchmark.harnesses.oss.packets collect --responses "$work/replies" \
  --model gpt-6-luna --effort medium --out "$work/cache.json"
python -m benchmark.harnesses headroom --difficulty standard --cache "$work/cache.json"
python -m benchmark.harnesses run --track oss --difficulty standard --cache "$work/cache.json" --out "$work/new"
python -m benchmark.harnesses replay --difficulty standard --cache "$work/cache.json" --folder "$work/new"
```
