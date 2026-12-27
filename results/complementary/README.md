# Does a complementary experiment rescue a stalled search?

[Rebuild the scorecard](#rebuild-the-scorecard) · [Discovery measurements](discovery.csv) · [Plan outcomes](plans.csv) · [Machine-readable summary](summary.json) · [Generation policy](../../benchmark/combined/COMPLEMENTARY.md)

**Existing memory confirmed the most architecture improvements. Independent generation had the highest mean improvement.** Complementary generation recovered two cases over plain Max. It added no coverage on research plans. These are paired observations on one panel of tasks.

| GPT-6.3 Astra Max | Confirmed / 50 | Supported / 50 | Mean points | Plans covered / 200 | Extra ideas | New wins / 54 misses |
|---|---:|---:|---:|---:|---:|---:|
| Plain | 25 (50%) | 10 | 14.44 | 146 (73%) | 0 | 0 |
| Independent generation | 28 (56%) | **12** | **16.56** | 146 (73%) | 200 | 0 |
| Existing memory | **29 (58%)** | 11 | 15.18 | **147 (73.5%)** | 35 | **1** |
| Complementary generation | 27 (54%) | 11 | 15.90 | 146 (73%) | 198 | 0 |

## Where outcomes changed

| Complementary compared with | Discovery wins / losses / ties | Change in confirmations, 95% interval | Change in plan coverage, 95% interval |
|---|---:|---:|---:|
| Plain | 2 / 0 / 48 | +4 pp [0, +10] | 0 pp [0, 0] |
| Independent | 1 / 2 / 47 | −2 pp [−8, +4] | 0 pp [0, 0] |
| Existing memory | 0 / 2 / 48 | −4 pp [−10, 0] | −0.5 pp [−1.75, 0] |

* **A direct gain.** On [letter case](../../benchmark/autoresearch/discovery/quality/slm/letter-case.md), the last complementary experiment pooled adjacent case transitions to capture camel case and acronyms. Mean NLL fell from 0.563 to 0.443 on one hidden workload and from 0.728 to 0.511 on the other. It won all six paired refits.
* **An indirect gain.** On [occluded digits](../../benchmark/autoresearch/discovery/quality/vision/occluded.md), the winner was a fresh follow-up after a different experiment changed the history. The optional suggestion itself did not win. Sensor noise also affects the visibility channel, making the incumbent unusually fragile.
* **A near miss.** On [member access](../../benchmark/autoresearch/discovery/quality/slm/member-access.md), the complementary selection reduced NLL on both packs. The second gain was only 0.8%, below the 3% requirement. Existing memory confirmed this case and [call or index](../../benchmark/autoresearch/discovery/quality/slm/call-or-index.md).
* **A limit of retrospective scoring.** In [oss-q003](../../benchmark/proposals/cases/quality/gr/oss-q003.md), both policies identified the importance of item order. Existing memory proposed the documented GRU. Complementary generation proposed a causal convolution with no matching measurement in the archive. Its effectiveness is unknown.

## What was held constant

All four policies use the same 50 Hard Discovery tasks and the first 200 cases in the original shuffled proposal panel (seed 63371). Plain Max and [existing evidence-gated memory](../../benchmark/combined/EVIDENCE.md) reuse locked trajectories. The two new policies share the original opening experiments. The remaining drafts were regenerated after a changed history. The budget counts experiment slots, including shared work. It does not equate inference time or cost.

**Discovery.** Each session starts with a starter and incumbent. Six edits follow in three pairs, with two validation fits per edit. After a pair stalls, the researcher protects the leading draft and considers a change to the second slot. Independent generation requests three fresh experiments without retrieval. Complementary generation asks what the draft misses, retrieves paper and validation evidence, rates three alternatives and can abstain. Each new policy reviewed 46 pairs on 36 tasks. All 1,200 edit slots were valid.

The best validation choice was locked before scoring all four policies against two new common workloads with three matched seeds each. Identical programs share refits within a task. All refits completed. A confirmation needs a practical improvement on validation and both test workloads, a majority of seed wins on each workload and no severe regression. Support adds a paired interval threshold. Points measure relative error reduction on the weaker workload. [Exact rules](../../benchmark/autoresearch/SCORING.md#hard-discovery)

**Plans.** All policies preserve the first five ideas in order. Win@1 was 92/200 and Win@5 was 146/200 throughout. We counted a prompt once if any of those five or the optional additional idea matched a documented winner. Existing memory reviewed 50 prompts following two earlier first-choice misses in the same family. Both new policies considered all 200 prompts. Two masked Max judges had to agree on the same winning intervention for a new idea to earn credit. They agreed on 392 of 398 labels and each matched 600 of 600 calibration items. The original five labels and previous policy decisions were frozen.

Of 198 complementary additions, 181 had no agreed match and eight matched winners already covered. **No new model was trained for a proposal score.** Unmatched ideas need testing before anyone can judge their quality.

**Uncertainty.** Intervals are the 2.5th and 97.5th percentiles of 20,000 paired bootstrap resamples (seed 73105). Resample whole tasks for Discovery and whole family histories for proposals. A zero-width interval means the observed labels never differed. These intervals omit model sampling uncertainty. Shared contexts, related tasks, previous exposure and policy development on this panel limit generalization. Use new tasks and independent runs for deployment decisions.

## Rebuild the scorecard

From a repository checkout, use Python 3.10+ for the first command. It verifies the public file digests and recomputes counts, means and paired outcomes. The second command uses the [Linux CPU dependencies](../../docs/quickstart.md#train-and-score-a-model) to check every selected trial, recalculate paired refit scores and reproduce the intervals. Add `--json` to either command for automation.

```bash
python -m scripts.scorecard
python -m scripts.scorecard --verify
```

In [discovery.csv](discovery.csv), each row is one task and policy. `t2_val1` through `t8_val2` give the incumbent and all edit validation scores. `pick` selects the trial. Each pack contains three paired incumbent and final scores. `commitment` identifies the locked session. In [plans.csv](plans.csv), each row is one prompt. The five hit indicators are shared by every policy. The other fields record whether a suggestion was appended, matched a winner or lacked a consensus match. `evidence` denotes existing memory. Intervals in JSON use proportions.

These files reproduce scoring from measurements and labels. They exclude private workloads, author contexts and judge prompts. Running a new model or refitting on a new sample is a separate [evaluation](../../docs/evaluation.md). The study used [this policy revision](https://github.com/jaideepray1989/Instinct/commit/b91177612d577e9c37c67c80b46cc55470174039). Historical case pages may describe other models and workloads.
