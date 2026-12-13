# Does KB with Reflect help a GPT coding agent beat no KB?

**We found no reliable gain after six proposals.** Across nine fresh pairs, the mean difference in held-out NDCG@10 was +0.000028 (+0.038%). Reflect won five pairs and lost four. The 95% paired bootstrap interval was [−0.00173, +0.00174] and the exact paired p-value was 0.9844. The wider interval including user and refit variation was [−0.00218, +0.00243]. The experiment cannot rule out a modest effect in either direction.

| Metric | No KB | KB with Reflect | Relative change |
|---|---:|---:|---:|
| **Test NDCG@10 at six attempts** | **0.073713** | **0.073741** | **+0.038%** |
| Test NDCG@10 at three attempts | 0.070794 | 0.069051 | −2.46% |
| Mean best validation NDCG@10 over attempts 1 to 6 | 0.081897 | 0.078221 | −4.49% |
| Final best validation NDCG@10 | 0.083952 | 0.082603 | −1.61% |
| Test Recall@10 at six | 13.04% | 13.24% | +1.49% |
| Test hit rate@10 at six | 14.57% | 14.80% | +1.56% |

**Search started slower with Reflect.** The starting validation NDCG@10 was identical at 0.068922. The no-KB agents led in mean running-best validation score in all nine pairs. Reflect caught up on test by six attempts. The recall and hit-rate estimates favored Reflect, but both confidence intervals included zero. For this task, the results support retaining the simpler no-KB workflow under a tight search budget.

| Six-attempt test NDCG@10 | No KB | KB with Reflect | Relative change |
|---|---:|---:|---:|
| Musical Instruments | 0.051270 | 0.051438 | +0.33% |
| Digital Music | 0.096156 | 0.096045 | −0.12% |
| GR | 0.073691 | 0.073781 | +0.12% |
| SLM | 0.074350 | 0.073788 | −0.76% |
| DNN | 0.073099 | 0.073655 | +0.76% |

## How the agents used evidence

All nine Reflect agents chose the description playbook as the first focus across all six tasks. In wave two, they chose descriptions in 30 of 54 task decisions, the shared-reviewer graph in 18 and category matching in six. Six decisions included an explicit retest plan.

[An exploratory code check](usage.py) set each signal to zero on the first 32 validation rows per task and checked whether any output logit changed by more than 0.0001. All nine unaided agents used the shared-reviewer graph in their first proposal across every task. None of the Reflect agents did. All final selections in both arms used it. The first three trials were submitted together. This pattern describes a difference in exploration and cannot identify the cause of the score gap. All 648 proposals produced valid scores and responded to the learned logits. [Checks and counts](results/usage.json)

## How we compared the two arms

The [protocol](https://github.com/jaideepray1989/modelgrove/commit/0ea401b3c0610f3f8420a756783d127e5dab7a09) and assignments were frozen before the sessions. We used the [Reflect implementation at ff75509](https://github.com/jaideepray1989/modelgrove/tree/ff75509e2bd832df643b951c6b402b2a43f70ef2) without tuning it on these results. Each of nine pairs contained two fresh native GPT coding sessions. A session covered both datasets and all three model families. We launched pairs in batches, shuffled IDs and provided no parent chat. Sessions worked on a shared host in separate directories with isolation by instruction.

* **No KB.** Agents used the task, their own knowledge and their validation feedback. They wrote a short free-text plan for one designated trial in each wave.
* **KB with Reflect.** Agents had the same task and planning budget. They also received a compact view of up to twelve choices from the nine implementation graphs and 270 auxiliary validation records. The ledger included the pilot and Patio studies. We excluded all prior target experiments and any exposure to the two target datasets. Reflect filtered comparisons by model, metric, direction, five epochs and mixed reference. Only the Patio study supplied matched external contrasts. We hid the default policy. Agents could select an idea or abstain. The runner bound their choice, reason and proposed check to the packet ID and validated each submission with the API.
* **Adaptation.** In both arms the agent wrote three formulas, observed validation scores and wrote three more. The other two proposals per wave were open. Only the designated trial was tagged for the Reflect feedback loop. Each second-wave packet included the relevant first-wave results from the same session and task. Both arms could vary their formulas by task. Evidence length and elapsed reasoning time were not matched.

We reused the [reranking benchmark](../incremental/README.md) with new sessions and new training seeds. The 2014 Amazon five-core sets contain 811 eligible Musical Instruments users and 4,788 Digital Music users. The last two review dates per user provide validation and test targets. The task predicts which items a user reviews next. The scorer masks previously seen items and ranks the entire catalog. Each pair shares all inputs, including text, product metadata and graph signals, and the same five-epoch GR, SLM and DNN base models. Agents edit only the scoring formula. The treatment measures the combined effect of KB access and agent-driven Reflect. It cannot identify the separate effect of either component or establish optimizer convergence.

The raw data and MiniLM files matched the repository checksums. Validation and test split hashes matched the existing benchmark. This environment produced different training archive, encoded description and normalized graph hashes from the previous study. We pinned the newly computed inputs before the sessions. A second rebuild reproduced the new hashes. No previous session scores enter either arm. The benchmark authors had previously studied these datasets and splits.

## Verification and analysis

We [locked the programs and validation choices](https://github.com/jaideepray1989/modelgrove/commit/d86eccc9e41e047b65d6b467972136ec033d638a) before scoring test users. All 756 validation records, including the 108 starters, replayed with zero absolute error. Both arms kept the best validation result per task, including the starter and breaking ties by earliest trial. We scored both checkpoints on the same five fresh training seeds and test users. The [audit](results/audit.json) records validation replay error and checksums for the ten compressed test hit masks. The published test files contain means per session, task and training seed for [Instruments](results/instruments.csv) and [Music](results/music.csv). Individual masks stay local. A full CPU replay regenerates them for the joint bootstrap and independent rank decoding.

The predeclared primary outcome is the change in mean test NDCG@10 after six attempts. The metric rewards placing the correct items near the top of the list. We took equal-weight averages over domains, families and refit seeds within each session, then subtracted no KB from Reflect within each pair. Relative lift divides the mean difference by the no-KB mean. The exact two-sided sign-flip test uses all 512 sign assignments. The 95% percentile intervals use 10,000 paired bootstrap draws. A sensitivity analysis also resamples refit seeds and users within each domain, sharing indices across arms and families. Neither interval samples new domains or GPT versions. All other endpoints are descriptive. The nine pairs are the independent units. The tasks, attempts and refits are repeated measurements.

[Task](TASK.md) · [Agent prompt](PROMPT.txt) · [Submitted programs, plans and notes](programs) · [Agent decisions and displayed briefs](results/decisions.json.gz) · [Validation records](results/validation.jsonl.gz) · [Pair scores](results/pairs.csv) · [All estimates](results/summary.json)

## Reproduce

In a clean checkout use Python 3.12 and NumPy from the [benchmark environment](../requirements.txt). The offline tests reconstruct the agents' evidence packets, validate the submitted choices and check the primary comparison from the aggregate files. One additional test for decoding individual masks runs only after the full replay. They require neither PyTorch nor a model service.

```bash
cd benchmark/agent_reflect
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m unittest test_study -v
python aggregate.py
```

For a full CPU replay of the archived decisions, use a disposable checkout with the benchmark PyTorch, Transformers, Accelerate and safetensors dependencies. The existing fetch script also downloads unrelated assets. The input checks stop on numerical drift. Start with no local hit masks. The scorer writes new files exclusively.

```bash
cd benchmark
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
bash fetch.sh
cd agent_reflect
python inputs.py splits
python inputs.py features
python inputs.py val
python evaluate.py val --workers 2
python usage.py
python inputs.py test
mv results/audit.json .work/published-audit.json
python evaluate.py test --workers 3
python -m unittest test_study -v
python evaluate.py summary
python aggregate.py export
```

A new set of coding agents constitutes a new experiment. To run it, keep the data manifests, use a new output location for the session files and avoid exposing published programs or results. In a fresh disposable copy with no assignment, decision archive, selection, programs or score outputs yet, run `python session.py setup` after building validation inputs. Give each independent session [the prompt](PROMPT.txt) with its assigned ID. After all submissions, use `python lock.py` before replay or test.
