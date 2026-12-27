# Does a complementary experiment rescue a stalled search?

[Rebuild the scorecard](#rebuild-the-scorecard) · [Discovery measurements](discovery.csv) · [Plan outcomes](plans.csv) · [Machine-readable summary](summary.json) · [Generation policy](../../benchmark/combined/COMPLEMENTARY.md)

**Existing memory confirmed the most architecture improvements. Independent generation had the highest mean improvement.** Complementary generation recovered two cases over plain Max. It added no coverage on research plans. These are paired observations on one panel of tasks.

| GPT-6.3 Astra Max | Confirmed / 50 | Supported / 50 | Mean points | Plans covered / 175 | Extra ideas | New wins / 34 misses |
|---|---:|---:|---:|---:|---:|---:|
| Plain | 25 (50%) | 10 | 14.44 | 141 (80.6%) | 0 | 0 |
| Independent generation | 28 (56%) | **12** | **16.56** | 141 (80.6%) | 175 | 0 |
| Existing memory | **29 (58%)** | 11 | 15.18 | **142 (81.1%)** | 24 | **1** |
| Complementary generation | 27 (54%) | 11 | 15.90 | 141 (80.6%) | 173 | 0 |

## Where outcomes changed

| Complementary compared with | Discovery wins / losses / ties | Change in confirmations, 95% interval | Change in plan coverage, 95% interval |
|---|---:|---:|---:|
| Plain | 2 / 0 / 48 | +4 pp [0, +10] | 0 pp [0, 0] |
| Independent | 1 / 2 / 47 | −2 pp [−8, +4] | 0 pp [0, 0] |
| Existing memory | 0 / 2 / 48 | −4 pp [−10, 0] | −0.57 pp [−1.96, 0] |

* **A direct gain.** On [letter case](../../benchmark/autoresearch/discovery/quality/slm/letter-case.md), the last complementary experiment pooled adjacent case transitions to capture camel case and acronyms. Mean NLL fell from 0.563 to 0.443 on one hidden workload and from 0.728 to 0.511 on the other. It won all six paired refits.
* **An indirect gain.** On [occluded digits](../../benchmark/autoresearch/discovery/quality/vision/occluded.md), the winner was a fresh follow-up after a different experiment changed the history. The optional suggestion itself did not win. Sensor noise also affects the visibility channel, making the incumbent unusually fragile.
* **A near miss.** On [member access](../../benchmark/autoresearch/discovery/quality/slm/member-access.md), the complementary selection reduced NLL on both packs. The second gain was only 0.8%, below the 3% requirement. Existing memory confirmed this case and [call or index](../../benchmark/autoresearch/discovery/quality/slm/call-or-index.md).
* **A limit of retrospective scoring.** In [oss-q003](../../benchmark/proposals/cases/quality/gr/oss-q003.md), both policies identified the importance of item order. Existing memory proposed the documented GRU. Complementary generation proposed a causal convolution with no matching measurement in the archive. Its effectiveness is unknown.

## What was held constant

All four policies use the same 50 Hard Discovery tasks and the [175 retained cases](../README.md) from the original shuffled proposal panel (seed 63371). Plain Max and [existing evidence-gated memory](../../benchmark/combined/EVIDENCE.md) reuse locked trajectories. The two new policies share the original opening experiments. The remaining drafts were regenerated after a changed history. The budget counts experiment slots, including shared work. It does not equate inference time or cost.

**Discovery.** Each session starts with a starter and incumbent. Six edits follow in three pairs, with two validation fits per edit. After a pair stalls, the researcher protects the leading draft and considers a change to the second slot. Independent generation requests three fresh experiments without retrieval. Complementary generation asks what the draft misses, retrieves paper and validation evidence, rates three alternatives and can abstain. Each new policy reviewed 46 pairs on 36 tasks. All 1,200 edit slots were valid.

The best validation choice was locked before scoring all four policies against two new common workloads with three matched seeds each. Identical programs share refits within a task. All refits completed. A confirmation needs a practical improvement on validation and both test workloads, a majority of seed wins on each workload and no severe regression. Support adds a paired interval threshold. Points measure relative error reduction on the weaker workload. [Exact rules](../../benchmark/autoresearch/SCORING.md#hard-discovery)

**Plans.** We retained the original choices on the 175 included prompts. Win@1 was 90/175 and Win@5 was 141/175. Existing memory appended 24 ideas after reviewing earlier misses. Independent and complementary generation appended 175 and 173 respectively. Each prompt earned at most one hit. Two masked judges had to agree on the same documented winner for a new idea to earn credit.

Of 173 complementary additions, 157 had no agreed match and eight matched winners already covered. **No new model was trained for a proposal score.** Unmatched ideas need testing before anyone can judge their quality.

**Uncertainty.** Intervals are the 2.5th and 97.5th percentiles of 20,000 paired bootstrap resamples (seed 73105). Resample whole tasks for Discovery and whole family histories for proposals. A zero-width interval means the observed labels never differed. These intervals omit model sampling uncertainty. Shared contexts, related tasks, previous exposure and policy development on this panel limit generalization. Use new tasks and independent runs for deployment decisions.

## Rebuild the scorecard

From a repository checkout, use Python 3.10+ for the first command. It verifies the public file digests and recomputes counts, means and paired outcomes. The second command uses the [Linux CPU dependencies](../../docs/quickstart.md#train-and-score-a-model) to check every selected trial, recalculate paired refit scores and reproduce the intervals. Add `--json` to either command for automation.

```bash
python -m scripts.scorecard
python -m scripts.scorecard --verify
```

In [discovery.csv](discovery.csv), each row is one task and policy. `t2_val1` through `t8_val2` give the incumbent and all edit validation scores. `pick` selects the trial. Each pack contains three paired incumbent and final scores. `commitment` identifies the locked session. In [plans.csv](plans.csv), each row is one prompt. The five hit indicators are shared by every policy. The other fields record whether a suggestion was appended, matched a winner or lacked a consensus match. `evidence` denotes existing memory. Intervals in JSON use proportions.

These files reproduce scoring from measurements and labels. They exclude private workloads, author contexts and judge prompts. Running a new model or refitting on a new sample is a separate [evaluation](../../docs/evaluation.md). The study used [this policy revision](https://github.com/jaideepray1989/Instinct/commit/b91177612d577e9c37c67c80b46cc55470174039). Historical case pages may describe other models and workloads.
