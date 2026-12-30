# Can a candidate add something the leader is missing?

The [researcher](../../evidence_blocks/complement.py) gives Astra Max an estimate of conditional training signal in addition to the [previous standalone diagnostic](../readout/README.md). Every implementation is evaluated at initialization. The author sees projected training signals for all 24 options in the architecture family after four released experiments. Only one block can advance to the blind review. The independent fifth experiment stays fixed.

[Protocol](PLAN.md) · [Run the researcher](../../../../docs/ranked-memory.md#estimate-what-a-correction-adds-to-the-leader) · [Verification code](verify.py)

**The mean rose slightly above equally provisioned Max, but the advantage depends on a single task.** Five task means improved, four tied and five regressed. Omitting Catalog Center reduced the difference from +0.00008343 to −0.00014237. The comparison did not pass the advancement criteria. These results do not demonstrate a statistically significant improvement. Keep the current default.

## Public validation after six edits

| Researcher | All 14 | DNN | GR | K wins / ties / losses |
| --- | ---: | ---: | ---: | ---: |
| K · Both diagnostics and expanded reflection | 0.89383095 | 0.90783572 | 0.87982618 | — |
| N · Equally provisioned Max | 0.89374752 | 0.90769301 | 0.87980203 | 5 / 4 / 5 |
| U · Both diagnostics without reflection | 0.89382680 | 0.90782743 | 0.87982618 | 1 / 12 / 1 |
| X · Original expanded ranked memory | 0.89432195 | 0.90745782 | 0.88118609 | 3 / 7 / 4 |
| M · Current ranked memory | 0.89430139 | 0.90742447 | 0.88117832 | 3 / 7 / 4 |
| K0 · Standalone diagnostic with reflection | 0.89370075 | 0.90757532 | 0.87982618 | 1 / 12 / 1 |
| U0 · Standalone diagnostic without reflection | 0.89370421 | 0.90758224 | 0.87982618 | 1 / 11 / 2 |

Higher NDCG@10 is better. Against N, K gained 0.000143 on DNN (one win, two ties, four losses) and 0.000024 on GR (four wins, two ties, one loss). The three draw means favored K by 0.000066, 0.000022 and 0.000162. They share the same 14 tasks. Leaving out a single task moved the overall gap from −0.000142 to +0.000194. K remained 0.000491 below X and 0.000470 below M overall.

## Which decisions improved?

**Catalog Center.** A distant outlier can pull the average item vector away from the main cluster. Two items can have the same distance to that average even when one is much closer to its neighbors. The top residual candidate `consensus_radius_margin` contrasts inner and outer items to learn a shift of the center, and compares each item with a rival. Both authors chose it on all three draws. They scored 0.782134, up from 0.780254 with the previous diagnostic and 0.779115 for N. This was the only task where K improved over K0.

**Substitutes.** Both authors favored `concentrated_miss_margin`, which measures how strongly the discrepancies concentrate on one feature. The signal described a residual, but the reviewer chose the standalone model in all three draws. It failed to improve on the earlier selection. K retained 0.960842, down from K0's 0.960899. All seven GR task means tied K0. On Intent Blend the highest-ranked correction still missed a standalone alternative that scored 0.871270 versus K's 0.862323.

K changed blocks on 16 of 42 histories compared with K0. Only five retained scores changed, across two tasks. U changed blocks on 20 histories compared with U0. These comparisons also involve resampling the authors. The data cannot isolate an effect of the diagnostic alone.

## Did the reflection add value?

In the controlled K versus U comparison, the authors differed on five proposals, and only two retained scores changed. Both differences occurred in draw two. The reflection arm gained 0.000545 on Scarcity and lost 0.000371 on Distinctiveness in that draw. All other pairs retained the same finalist. The mean K minus U gap was +0.00000414. Both arms retained edit six on 14 of 42 histories.

The K shortlist left 0.001929 of mean NDCG available outside the three eligible choices. Blind voting lost another 0.000268 compared with the best of those three choices. Even perfect selection from the actual K shortlists would have reached 0.894099, below X. The earlier unrestricted best of 49 alternatives reached 0.896028. Those hindsight values cannot be achieved by inspecting the validation outcomes before selection.

## Independent check of the residual ordering

| Within each history | All | DNN | GR |
| --- | ---: | ---: | ---: |
| Pairwise concordance with raw residual scores | 54.38% | 60.19% | 48.58% |
| Mean predicted rank of the best residual among 24 | 7.86 | 7.10 | 8.62 |
| Best residual ranked first | 5 / 42 | 3 / 21 | 2 / 21 |
| Best residual ranked in the top three | 11 / 42 | 6 / 21 | 5 / 21 |
| Mean retained score for the top signal | 0.894062 | 0.908205 | 0.879920 |
| Mean retained score under uniform residual choice | 0.893800 | 0.907686 | 0.879913 |

These checks score a fixed ordering separately from the actual researchers. For every history, compare the raw two-seed scores of all pairs of residuals. Omit tied outcomes and give tied predictions half credit. The final two rows use the retained score after the lock. Uniform choice is the exact mean across the 24 branches, including options an author might reject. K chose the highest-ranked block 18 times, U 19 times. The relationship was weak on DNN and close to chance on GR. Using the signal as a mandatory rank would be hard to justify.

## What the experiment isolates

The [fixed plan](PLAN.md) compares K, the enhanced researcher using the entire expanded KB, with N, equally provisioned Astra Max. N writes an independent challenger. Each gets one design opportunity and six measured edits. Their code access, prompt lengths, forward passes and calls differ. This is a comparison of workflows.

The more controlled comparison is K against U. Both get the same architecture library, original standalone summaries, projected training signals, earlier observations, opening and final plans. Only K receives the plan-aware reflection and verified anchors from the KB. All 24 blocks per family were eligible in every case. The agent still adapts the evidence before filtering for relevance. The screen and final vote receive code and the common history without author rationale, diagnostics or evidence identifiers.

K0 and U0 are the matched authors from the previous [standalone readout study](../readout/README.md). X is the original [expanded-library policy](../expanded_ranked/README.md), M the current ranked policy. Both X and M constrain authors to a preassigned template. These historical comparisons combine changes in context, decisions and sampling.

## How the signal works

At three random initializations, build a basis from the current leader's centered scores and twelve local responses to random score directions. Use a singular value decomposition on normalized columns, retaining values above one millionth of the largest. No labels enter this step. The training programs expose architecture code and score summaries. The trained model weights are unavailable.

For each of the 24 corrections, perturb its last linear weights in six Gaussian directions and their negatives. For a GR pointer, inspect its output with the gate open. Remove constant item shifts, project away the leader basis and divide by the original root mean square of the change. The share of the original squared length left over is the novelty statistic. For each row take the change at the correct item minus the expected change under the initial leader probabilities. Average within eight disjoint training batches of 256 rows each. Multiply the averages across distinct batch pairs at the same direction and seed, then average over pairs, directions and seeds.

A useful direction can be learned with either sign. A consistently negative change across batches also gives a positive product. Independent noise need not repeat. The computation never selects a direction, fits a probe, uses validation targets or changes any model weights. The resulting priority describes behavior at initialization. An actual correction retrains jointly with its parent and can behave very differently. See the [implementation](../../evidence_blocks/complement.py).

## Limits on inference

Every task, original planning draw and public catalogue outcome was familiar before this study. All new author and reviewer requests were isolated from the later outcomes, but that does not turn the tasks into a fresh test set. The previous public census serves as an audit of alternative choices. It includes potentially irrelevant blocks the live screen might reject. It cannot be counted as a researcher's performance.

The results use retained validation NDCG@10, averaging official seeds 209 and 331, then three paired draws within task and finally tasks with equal weight. Differences up to 10⁻¹² count as ties. Each policy can only change edit six. Repeated draws share tasks and programs. A positive difference here would be exploratory. The [original private comparison](../expanded_ranked/README.md) between X and N remains 6.081 versus 5.273 Instinct points with Holm-adjusted p = 0.129. This study used no private panels.

## Execution and checks

The study reused three complete Astra Max planning draws and their opening plan-aware consultations. The expanded directory includes 700 mechanism records alongside the original KB and literature supplement. The host verified author inputs and the same 1,008 implementation and signal entries across arms. The 42 histories contained 24 distinct task and leader pairs. Recomputing the 336 standalone scores and 1,008 conditional summaries independently reproduced all values.

Six fresh GPT-6.3 Astra Max contexts each processed all 14 tasks for one draw and one arm. We obtained 84 block choices, with both modes admitted in every case. Identical screen and ranking requests within each draw shared responses. There were 47 distinct requests at each stage. Each stage reused 39 exact matches against earlier requests in the same draw and received eight fresh judgments, batched in a separate context per draw. The reviewers could see several proposals for the same problem in a batch. The author contexts were separate.

After freezing all decisions, 16 of 84 sixth slots reused archived N or X measurements. The other 68 slots needed 24 distinct pairs of CPU fits. The resulting scores and locks matched the earlier census. Every researcher received six edits. The baseline and incumbent are the two supplied trials. No additional experiment was used to construct the diagnostic. The extra forward passes, derivatives and use of public training labels are costs the N baseline did not incur.

## Reproducing the comparison

```bash
python -S -m examples.researchers.results.complement.verify
python -S -m unittest tests.test_complement_results
python -m unittest tests.test_complement_agent tests.test_complement_proxy
```

The first two commands require only Python. The final command uses the [CPU dependencies](../../../../benchmark/autoresearch/requirements.txt) for numerical tests. Run these commands from the repository root. Training diagnostics execute only approved programs. A source hash does not make untrusted Python safe.

| File | Contents |
| --- | --- |
| [profiles.csv](profiles.csv) | Training signal, novelty and rank for all 1,008 task, draw and residual combinations. Higher signal comes first. Exact ties use label order. |
| [choices.csv](choices.csv) | The chosen block, paper anchor when supplied, code identities for each eligible attachment and the final vote. |
| [runs.csv](runs.csv) | The 84 new six-edit histories plus the N and X historical controls. The seed columns describe edit six. The score columns describe the model kept after validation. |
| [pairs.csv](pairs.csv) | Per-history outcomes and gaps. The reference labels are N, U, M, X, K0 and U0. The best-of-49 ceiling comes from the previous [operator analysis](../readout/census.csv). |
| [tasks.csv](tasks.csv) and [groups.csv](groups.csv) | Task means and aggregate results for the two families, three draws and all tasks. Wins, ties and losses use task means for family and overall rows. |
| [omit.csv](omit.csv) | Recomputed differences leaving out one task at a time. |

The verifier checks that the committed choice matches an eligible program, that every public score matches the earlier candidate outcome and that all contrasts follow the same lock and averaging rules. The separate replay archive also rebuilds the training signals and checks every author prompt, screen and vote against its recorded inputs.
