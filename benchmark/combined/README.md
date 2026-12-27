# Combined Reflection for ML architecture search

[Astra Max · Hard Discovery and research plans](../../results/complementary/README.md)

[Complementary generation](COMPLEMENTARY.md) · [Evidence-gated researcher](RESEARCHER.md) · [Evidence-gated ranking](EVIDENCE.md) · [Selective and full selective memory](SELECTIVE.md) · [Discovery experiment memory](EXPERIENCE.md) · [Three-arm scorecard](RESULTS.md) · [30 arXiv sources](../paper_memory/PAPERS.md) · [Study plan](plan.json) · [API guide](../../REFLECT.md#combined-reflection)

Can an agent break a plateau more often if it reads a paper insight alongside its own failed experiments and validation results from other tasks?

**The measured advantage over plain High was small and uncertain.** Combined confirmed one extra break on the primary workload and three extra breaks on replication. Its lead over plain High was 1.1 percentage points on the primary comparison, with a paired 95% interval from −2.2 to +4.4 points. The ranking against literature alone reversed between packs.

| GPT-6.3 Astra High | Primary | Replication | Same choice confirmed on both |
|---|---:|---:|---:|
| Plain | 44/90 (48.9%) | 53/90 (58.9%) | 39/90 (43.3%) |
| Literature only | 47/90 (52.2%) | 54/90 (60.0%) | 44/90 (48.9%) |
| Combined Reflection | 45/90 (50.0%) | 56/90 (62.2%) | 43/90 (47.8%) |

Averaging the two pack rates gives 53.9% for plain High and 56.1% for both reflection modes. This average counts each selection twice. The last column asks the stricter question of whether the same selection broke the plateau on both workloads.

**Where the difference narrowed.** The opening batch differed from plain High in 66 of 90 searches. The final architecture differed in 37. Only three paired searches changed the primary pass/fail outcome, with two favoring Combined and one favoring plain High. Combined beat plain High on [rotor-band detection](../autoresearch/plateau/quality/temporal/rotor-band.md) in order 731 and [alcohol estimation](../autoresearch/plateau/quality/tabular/assay-alcohol.md) in order 946. Plain High beat Combined on [agreement](../autoresearch/plateau/quality/slm/agreement.md) in order 247. Both primary gains became ties on replication, while the agreement loss persisted. Combined's replication advantage came from other searches.

## What the researcher saw

Each of the [30 Plateau tasks](../autoresearch/plateau/README.md) fixes the problem, architecture grid and optimizer. There are 24 quality tasks and six compression tasks. All three arms used GPT-6.3 Astra at High reasoning effort. After four recorded validation trials, the researcher proposed three new architectures at once, received their measured scores, then proposed one last architecture. The evaluator selected the best eligible model across all eight trials.

| Arm | After four trials | After seven trials |
|---|---|---|
| Plain High | Task, allowed settings and validation results | New validation results |
| High + Literature | Same information and up to two paper notes | New validation results |
| High + Combined Reflection | Same task and results, local diagnosis and up to two feasible single-setting tests with paper notes and external evidence | New results, updated diagnosis and freshly ranked tests against the current leader |

Each researcher could cite one displayed note per submission or ignore the notes. The [shared instructions](../paper_memory/worker.txt) allowed independent proposals and combinations of changes. Advice never occupied a trial slot automatically. The [scorecard](RESULTS.md#did-combined-test-the-suggested-architecture) separates self-reported citations from exact tests against the current leader.

## How Combined Reflection works

1. **Identify what failed.** Compare each observed configuration with the best eligible one. Record signed quality changes, elements saved, gate failures and which settings changed. If a miss changed several settings at once, its cause remains uncertain.
2. **Construct a test.** Use a [family-level mapping](protocol.py) from available settings to concepts in the [paper graphs](../paper_memory/graphs/) and related interventions in other experiments. Discard configurations already measured, settings outside the grid and actions without comparisons. A mapping can be approximate. For example, gated pooling on another task can motivate a test of query pooling.
3. **Check earlier measurements.** The [history builder](history.py) extracts 544 single-setting comparisons from 51 simulated Search and Transfer tasks, each measured on two validation seeds. It excludes every Plateau task and every real-data source. The direction of each comparison is aligned with the proposed change. A donor task counts once as positive if every relevant change on every seed improved quality, negative if every change hurt, and mixed otherwise. These are analogies. Their scores do not predict the size of an improvement on the target.
4. **Rank and refresh.** [Combined mode](../../modelgrove/combined.py) adds `(positive − negative) / (donors + 2)` to lexical paper relevance. It subtracts 0.25 for a setting previously tried alongside other changes and another 0.25 if such a trial failed a quality gate. In compression tasks it adds 0.25 for positive mean size savings in the source comparisons. It returns at most two distinct axes from different papers, preserving contradictory evidence. Negative majorities carry a caution. The review runs again after the three new measurements. The agent may abstain even when suggestions exist.

## An example from the language-model suite

In [statement prediction](../autoresearch/plateau/quality/slm/statement.md), the model sees 16 symbols and predicts the next Python statement category. Lower negative log likelihood (NLL) is better. In order 731, the initial leader used a dilated convolution, mean pooling, width 24, learned positions and a linear head. The attention variant had changed both the mixer and the head, so the poor result left the effect of each change unresolved.

| Trial | Architecture or change | Validation NLL |
|---|---|---:|
| 1 | Local convolution, last position, width 24, no position embeddings, linear head | 1.29867 |
| 2 | Initial leader | 1.16126 |
| 3 | From trial 2, switch to attention and a residual head | 1.16719 |
| 4 | From trial 2, switch to GRU and width 10 | 1.31044 |
| 5 | From trial 2, switch only to query pooling | 1.11458 |
| **6** | **From trial 5, add a residual head** | **1.09902** |
| 7 | From trial 6, switch to attention | 1.16582 |
| 8 | From trial 6, switch to a local convolution | 1.11098 |

The first review linked [attention](https://arxiv.org/abs/1706.03762v7) to query pooling. Four related tasks favored the analogous readout and three gave mixed results. Trials 5–7 were proposed together. After measuring them, the refreshed review suggested isolating a [local convolution](https://arxiv.org/abs/1705.03122v3) against trial 6. Trial 8 lost, so trial 6 remained the selection.

On the first held-out pack, NLL fell from 1.21907 to 1.16700. On the second, it fell from 1.23107 to 1.20684. Both controls independently chose the same architecture without learned positions and also cleared the break threshold on both packs. This example shows how the advice changed after feedback. All three researchers found a solution.

[Combined decisions](results/sessions.jsonl#L87) · [Plain decisions](results/sessions.jsonl#L27) · [Literature decisions](results/sessions.jsonl#L57) · [Primary refits](results/pack1.jsonl#L87) · [Replication refits](results/pack2.jsonl#L87)

## Inspect a decision

From the repository root, install the [CPU benchmark dependencies](../autoresearch/requirements.txt). These commands show the review before the batch and again before the last proposal. Use `--output packet` to see individual donor trials, source links and evidence limits.

```bash
python -m benchmark.combined.inspect_case plateau.slm.statement
python -m benchmark.combined.inspect_case plateau.slm.statement --order 731 --after 7
```

For a custom query, export the scope and use the same API through the CLI. Changing the question can change the ranking and the packet ID.

```bash
scope=$(python -m benchmark.combined.inspect_case plateau.slm.statement --output scope)
python -m modelgrove reflect benchmark/paper_memory/graphs/slm.json \
  "Can a different readout preserve earlier line boundaries?" \
  --mode combined --scope "$scope" --dataset plateau.slm.statement \
  --model slm --metric nll --direction min -k 2
```

## Design and limits

The evaluator reused 180 unchanged, verified selections from [six earlier researcher contexts](../paper_memory/README.md) and added 90 selections from three new Combined contexts. Each context saw all 30 tasks in one of three orders. The three arms share order, trial budget and scoring. The researcher sessions took place at different times. The order seeds do not control model sampling. Provider-side sampling seeds and token counts were unavailable. The recorded model setting comes from the launch configuration.

All 270 selections were locked before the evaluator scored either new pack. The evaluator refit the starter, incumbent and selected model on three matched seeds per pack. It checked for disjoint seeds and different input tensors between packs. Both packs evaluate the same choices. Public sources can share underlying examples. The [scoring rules](../autoresearch/SCORING.md) require practical improvement on validation and held-out measurements. Size reductions must also pass quality gates against both starter and incumbent.

The primary comparison is the paired difference in confirmed breaks between Combined and plain High on pack 1. The bootstrap averages the three paired differences for each task, then resamples 30 tasks 20,000 times. The intervals describe these sessions. Related tasks can share data and each context spans many tasks. Replication checks whether the same choices generalize to another workload. The literature comparison, exact tests, subgroup results and individual examples are descriptive.

Combined changes the retrieved material, amount of text, feasibility filter, local feedback and retrieval schedule together. The comparison cannot isolate which change mattered. The pilot used separate model contexts with directory restrictions by instruction on one host. Treat these published cases and selections as development material.

## Verify or repeat

The [session log](results/sessions.jsonl), [primary results](results/pack1.jsonl) and [replication results](results/pack2.jsonl) share line numbers. The [receipts](results/receipts.json) bind the plan, paper graphs, donor history, controls, review stages, selections and test pack identities. Offline verification checks the recorded measurements and recomputes the summaries. The private workloads and refit seeds stay with the evaluator.

```bash
python -m benchmark.combined.report --check
python -m unittest discover -s tests -p 'test_autoresearch_combined.py' -v
```

To repeat with new Combined researchers and the same frozen controls, keep both test packs and the operator files outside participant environments. Use an empty directory and record both pack commitments before starting.

```bash
root="$HOME/instinct-combined-round"
mkdir "$root"
python -m benchmark.autoresearch provision "$root/pack1" --suite plateau
python -m benchmark.autoresearch provision "$root/pack2" --suite plateau
python -m benchmark.combined.experiment prepare "$root"
python -m benchmark.combined.experiment watch "$root" --workers 4
```

While the watcher runs, launch a fresh Astra High researcher for each of the three participant directories. Give each researcher only its own files and tell it to follow `worker.txt`. On separate hosts, relay the submission text and validated JSON to the operator. Relay the updated `rules.json` before `feedback.txt` for that participant. The final proposal uses the refreshed tags. After all three final submissions complete, run the evaluator and record the printed lock digest.

```bash
python -m benchmark.combined.evaluate "$root" "$root/results" --workers 4
python -m benchmark.combined.report --results "$root/results"
```
