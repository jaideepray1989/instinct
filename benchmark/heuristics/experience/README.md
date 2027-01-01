# Can a researcher replace raw experiment history with rules?

[Five-way comparison](RESULTS.md) · [All 42 rules](RULES.md) · [Study plan](plan.md) · [Parent benchmark](../README.md)

The pilot measures what an architecture researcher can learn from eight earlier experiments in the same problem family. A single experiment covers all eight combinations of three design switches. The agent gets two probes on a new population and must keep the starter or a tested design. It also makes two forecasts and an independent selection from a fixed shortlist.

## Findings

The three rules alone gave the highest allocation hit rate on both panels. On the primary panel they kept a competitive design in 121 of 168 decisions, compared with 113 for raw history. Raw history had the strongest transfer forecasts. Ranking gave the lowest mean allocation regret, 4.38 points against 5.53 for raw history. The 95% interval for the saving ran from −0.92 to +3.47. The data leave room for either policy to be better.

Ranking changed 28 second experiments. Ten new alternatives gained two hits and lost none. Eighteen repeats lost two and gained none. Total hits stayed at 118. Mean regret improved by 0.51 points relative to reflection, with a 95% interval of −0.16 to +1.24. Fresh private refits gave a 0.55 point saving and one net additional hit. The alternative and repeat groups were chosen by the reviewer, so this breakdown cannot establish a causal benefit of either action.

On [GR category routing](../cases/gr/routes-59b7639c.md), the first draw replaced a switch to the penultimate item with a recency ramp. That changed the second design from `110` to `101` and gained a hit. On the third draw the original policy had already proposed `101`. The reviewer repeated `100` and lost the hit.

## Compare the policies

| Policy | What the agent sees | What is new |
|---|---|---|
| Cold | Public target description, diagnostics and validation observations | Original locked control |
| Raw history | The same inputs plus eight source cue arrays and 64 validation means | Original locked control |
| Rules | Three empirical rules for the relevant mechanism | Which way to set each switch, exceptions and leave-one-out reliability |
| Reflection | The same rules applied to two provisional designs | Partner-specific evidence and compatible changes to those designs |
| Ranked | A fork of the corresponding reflection run after its first probe | A separate Astra Max reviewer ranks the proposed second experiment, eligible alternatives and a repeat |

The ranked branch inherits forecasts, first probe and independent selection. Only allocation can change. Its direct comparison with reflection measures the reviewer and the new second probe together. The two-probe protocol adapts the [last-experiment policy](../../../docs/ranked-memory.md) to a closed eight-design menu. It uses earlier experiments as evidence. No paper retrieval, model training on the history or experience from earlier evaluation targets enters the researcher.

## Replay with Python 3.12+

From the checkout root, run the following commands. The saved comparison requires only the standard library. Use fresh filenames for exports.

```bash
python -m benchmark.heuristics.experience
python -m benchmark.heuristics.experience --out scores.json --csv decisions.csv
python -m unittest discover -s tests -p 'test_heuristic*.py' -v
```

The CSV includes all 840 target, draw and policy combinations. Results for the new refits are attached to the same rows. The JSON includes the paired intervals and each second-probe change. The [saved responses](decisions.json) contain the two independent research conditions and the ranking branch. Every input packet is regenerated and checked against its digest before the evaluator scores a choice. The [original cold and experienced submissions](../results/astra.json) supply the two controls.

## From experiments to conditional rules

The [extractor](rules.py) uses only the cue and rounded validation means from the public source history. Turning on one switch has four effects, one per setting of the two other switches. Express each gain as a percentage of the source menu range with the practical margin as a floor. Reverse loss metrics so positive means helpful. Average the four effects for each source population. Each source gets one vote.

For each switch compute the difference between the on and off correlation cues. Choose a threshold that minimizes within-group squared error of the mean effect. Require at least two source populations on each side. If no split improves on the pooled mean, use a single group. Retain each group's average, source count, count favoring the change and four partner-specific effects. Refit the threshold eight times, predicting the omitted source each time. This reliability check is separate from evaluation on the 56 targets.

For GR session retrieval, the second switch averages the last four items in place of the first four. All five earlier populations above a correlation advantage of 0.0462 favored the change on average. None of the other three favored it. Relearning the threshold without each population gave seven correct directions out of eight. These numbers describe the source populations. A new target can still reverse the effect.

## How reflection and ranking work

1. **Draft.** Each Astra Max researcher proposes two initial designs using only the public target brief. In the independent selection task the agent drafts two designs from the common validation shortlist with instructions to ignore all earlier phases.
2. **Recall.** The two-call experimental memory uses an exact match on family, problem, axes and metric. A query includes both plans and the target cue. It prioritizes their disagreements and also checks shared choices. An unknown mechanism returns no evidence.
3. **Reflect.** The reader looks up the applicable branch for each bit and the partner-specific effect in both drafts. It flags reversals and counts counterexamples. The reader is deterministic and uses Instinct’s [reflection response validator](../../../core/memory/mechanisms.py). The rules-only condition sees the static summaries. In reflection the researcher also receives the local assessment.
4. **Adapt and filter.** The [agent](agent.py) translates the effects into single-switch changes. It rejects unrelated, nonpositive and invalid changes. The priority is the estimated gain times the leave-one-out success fraction and a support discount of n divided by n plus two. A conflicting partner effect halves the priority. These estimates help propose experiments and have no role in scoring.
5. **Rank late.** The reviewer gets the first observation and a neutral menu in a deterministic shuffled order. This includes the independent second draft, a repeat and up to two other distinct memory proposals. The reviewer receives neither the previous second result nor the previous lock. It ranks every label or abstains. If the winner changes, the evaluator discloses only the new second validation result alongside the first. The reviewer then locks the starter or a measured design. Unchanged experiments retain their previous lock.

## Evaluation boundaries

The [staged evaluator](experiment.py) accepts a prefix of answer batches and produces the next participant packet. Keep the panel, private measurements, previous submissions and checksums in a separate evaluator directory. Only export the current packet. Read the [researcher instructions](participant.md), [reviewer instructions](reviewer.md) and [parent scoring protocol](../PROTOCOL.md) before collecting a fresh study.

The comparison uses the published simulated cohorts. Each draw used a new context for the full batch of 56 targets. Isolation across targets and compliance with the selection-only instructions relied on the participants following the protocol in a shared workspace. The source summaries are fixed. Researchers could write their own Python policies. No claim about inference cost or transfer to production data follows from this comparison.
