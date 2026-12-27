# Does paper memory help an ML researcher break a plateau?

[Scorecard](RESULTS.md) · [Literature notes](PAPERS.md) · [Frozen design](plan.json) · [Participant instructions](worker.txt) · [Receipts](results/receipts.json)

## Findings

**Paper retrieval did not reliably improve the confirmed break rate.** Across three orders of the same 30 tasks, the memory arm gained one break on the primary pack and lost six on replication. The second pack used the same locked choices. A deployment decision based on this pilot alone would favor keeping retrieval optional.

| Confirmed breaks | Astra High | Astra High + Reflect | Difference |
|---|---:|---:|---:|
| Primary test pack | 53/90 (58.9%) | 54/90 (60.0%) | +1.1 pp |
| Replication pack | 55/90 (61.1%) | 49/90 (54.4%) | −6.7 pp |
| Same selection confirmed on both packs | 44/90 (48.9%) | 45/90 (50.0%) | +1.1 pp |

The primary paired 95% task-bootstrap interval was −2.2 to +4.4 percentage points. On replication it was −13.3 to −1.1 points. Under the stricter interval criterion, 9 memory selections and 5 plain selections had support on both packs. These secondary results describe six researcher contexts and are sensitive to workload draws.

### How often did the papers change a decision?

Reflect offered a note on 29/30 tasks. The memory researcher reported using a note on 32/90 continuations. A cited submission produced the locked model on 18 occasions. On 12 of those, plain High independently selected exactly the same model. Only six cited selections differed from the plain choice. Each of the three primary and six replication disagreements about confirmation came from continuations where the memory researcher cited no note. An unacknowledged influence is still possible.

The retrieval was concentrated. The [DeepFM](https://arxiv.org/abs/1703.04247v1) note for dense models accounted for 18 of 39 batch and follow-up citations. Some paper suggestions involved operations outside the task's available axes. The [Combined Reflection follow-up](../combined/README.md) filters by feasible changes and uses validation feedback. A length-matched placebo would help distinguish the effects of evidence and additional context.

### Two illustrative cases selected after scoring

- **[Digit proportion](../autoresearch/plateau/quality/sets/digit-share.md)** · In order 247 the memory researcher cited [Deep Sets](https://arxiv.org/abs/1703.06114v3) and chose mean pooling with a single tanh encoder. Plain High used moment pooling and a stacked SiLU encoder. Memory had lower RMSE on both packs (0.10026 versus 0.10553 and 0.10506 versus 0.11203). Both broke the plateau on the first pack. Neither beat the incumbent on the second. [Plain submission](results/sessions.jsonl#L62) · [Reflect submission](results/sessions.jsonl#L92)
- **[Negative feedback](../autoresearch/plateau/quality/gr/dislikes.md)** · In order 946 both selected attention and shared slots. Plain High used additive events and achieved 0.88095 and 0.87015 NDCG@10. The memory researcher used paired events and achieved 0.87183 and 0.86449. Only plain High broke the plateau on both packs. The memory researcher abstained on both proposals. [Plain submission](results/sessions.jsonl#L138) · [Reflect submission](results/sessions.jsonl#L168)

## What changed between arms

The operator launched six independent researcher contexts with **GPT-6.3 Astra at High reasoning effort**. Three used validation feedback alone. Three received optional paper notes alongside the same feedback. Each pair saw the same 30 [Plateau](../autoresearch/plateau/README.md) tasks in a different shuffled order. The order seeds control the task order only. Model sampling seeds and token counts were unavailable. The model setting comes from the operator's launch configuration. The receipts bind the experiment materials and decisions without independently authenticating the model provider.

All 30 tasks concern ML architecture development. The researcher selects from 108 or 144 configurations, with identical inputs and optimization budgets within each task. The first four recorded trials supply an incumbent and two unsuccessful changes. Both arms get the same problem, architecture options and validation scores. Each researcher proposes three untried architectures as a batch, sees their measured results and submits a final new architecture. The evaluator locks the best eligible validation choice across the eight trials. The model cannot choose again after seeing a test result.

The memory arm gets **up to two notes after the common four-trial history**, before its first new proposal. No second retrieval occurs. Each note contains a paper ID, an architecture insight, a transfer limitation and a proposed check. The participant can abstain or attribute each submission to one displayed note. The plain arm gets no cards. The prompts, format checks, trial budgets, tie breaks and seeds are otherwise identical. The additional text changes context length. There is no length-matched placebo arm.

### What Reflect retrieves

Two curators independently covered separate model families without reading the benchmark cases or their solutions. A further compact vision example completes the collection. The 32 short interpretations draw on **30 arXiv abstracts**. DeepFM and the temporal convolution study each have two family-specific notes. The [index](PAPERS.md) links to the arXiv versions. These are manually curated hypotheses. They do not supply validation measurements, benchmark answers, prior participant decisions or verified implementation recipes.

[Retrieval](retrieval.py) selects a family graph, then calls `modelgrove.reflect` in review mode using the public title, problem and architecture axis names. The lexical relevance filter may return fewer than two notes. The operator removes the default policy pick and validates each researcher attribution against the packet ID. No experiment ledger is passed. The stricter critique mode requires matched trial evidence that abstracts alone cannot supply. This test isolates static literature retrieval. It does not evaluate persistent learning across tasks, full-paper reading or a KB populated with prior benchmark outcomes.

Try a query offline from the repository root.

```bash
python -m modelgrove reflect benchmark/paper_memory/graphs/sets.json \
  "How can an encoder preserve permutation invariance and interactions within a set?" \
  --dataset example --model sets --metric rmse --direction min -k 2
```

### Scoring and uncertainty

The primary endpoint is the paired difference in [confirmed break rates](../autoresearch/SCORING.md) on the first test pack. Quality tasks require a practical gain on both splits and wins on at least two of three refits. Size tasks must preserve quality against both starter and incumbent. A failed gate earns no break. The supplementary interval-supported criterion uses paired seed differences. Scores use the full assigned arm, including every abstention and empty retrieval.

The evaluator committed all 180 selections before held-out scoring. Each new proposal received two validation fits. Each locked selection, starter and incumbent were refit on three matched seeds per pack, sharing identical fits within a session. The second pack tests the same locks on fresh inputs and initialization seeds. The operator verified different input tensors and disjoint refit seeds on all 30 tasks. Tasks based on public sources can still reuse underlying examples.

The descriptive bootstrap averages the three paired differences for each task before resampling 30 tasks with replacement 20,000 times. There are only six model contexts. Tasks share families and sometimes source data, and repeated identical configurations do not furnish independent evidence. The replication holds participant choices fixed. Treat the interval as conditional on these runs. A tagged idea can coincide with what the researcher already intended. Neither a citation nor an abstention establishes causal influence.

## Audit the measurements

Install the [CPU dependencies](../autoresearch/README.md#run-an-experiment). The checks below require neither a model service nor private packs.

```bash
python -m benchmark.paper_memory.report --check
python -m unittest discover -s tests -p test_autoresearch_paper_memory.py -v
```

The verifier rebuilds the family graphs from [cited notes](papers.jsonl), checks the participant packet and submitted decision hashes, verifies the immutable starts and all validation choices, recomputes quality gates and paired refit assessments, and checks identical architecture measurements within a pack. The [session log](results/sessions.jsonl) and [primary](results/pack1.jsonl) and [replication](results/pack2.jsonl) results share line numbers. The scores omit private data and test seeds.

## Run a fresh round

Use new directories outside the checkout. Keep the evaluator and test workloads inaccessible to participants. For the pilot, contexts were separate with explicit directory restrictions on a shared host. Directory restrictions were enforced by instruction on the shared host. Use isolated machines or containers for untrusted evaluations.

```bash
root="$HOME/instinct-paper-round"
mkdir "$root"
python -m benchmark.autoresearch provision "$root/pack1" --suite plateau
python -m benchmark.autoresearch provision "$root/pack2" --suite plateau
python -m benchmark.paper_memory.experiment prepare "$root"
python -m benchmark.paper_memory.experiment watch "$root" --workers 4
```

Record the two printed pack commitments externally. While the evaluator watches, launch a fresh model context for each of the six directories under `participants` with the [planned model and effort](plan.json). Give each context only its own files and the same instruction to follow `worker.txt`. For isolated hosts relay only the two submitted text files and their validated JSON requests to the operator, and send back only that participant's `feedback.txt`. The watcher processes every first batch before that participant's second proposal. It exits after all six final batches are locked. No hosted model API is bundled.

```bash
python -m benchmark.paper_memory.evaluate "$root" "$root/results" --workers 4
python -m benchmark.paper_memory.report --results "$root/results"
```

Archive the printed lock digest before reviewing any held-out output. New model calls and new packs can yield different outcomes. The checked-in cases, notes, decisions and both evaluation packs are retired as blind leaderboard material.
