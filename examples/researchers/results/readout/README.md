# Can scoring-layer diagnostics help Astra Max use the expanded KB?

**The new researcher did not beat Max.** On 14 DNN and GR tasks, giving both researchers identical training summaries produced nearly identical choices. Supplying an additional plan-aware reflection changed the retained architecture only twice in 42 pairs. Both changes lowered public validation NDCG@10. The [advancement rule](PLAN.md) failed. Keep the original ranked policy as the default.

[Researcher code](../../evidence_blocks/readout.py) · [How to run it](../../../../docs/ranked-memory.md#show-the-author-how-the-scoring-layer-responds) · [Previous comparison](../matched_library/README.md)

## Results after six experiments

| Researcher | All 14 | DNN | GR |
| --- | ---: | ---: | ---: |
| K · Training summaries and expanded reflection | 0.89370075 | 0.90757532 | 0.87982618 |
| U · Same summaries without reflection | 0.89370421 | 0.90758224 | 0.87982618 |
| K minus U | −0.00000346 | −0.00000692 | 0.00000000 |
| K wins / ties / losses vs U | 0 / 12 / 2 | 0 / 5 / 2 | 0 / 7 / 0 |
| K0 · Same catalogue with reflection before adding summaries | 0.89372891 | 0.90763164 | 0.87982618 |
| U0 · Same catalogue without reflection before adding summaries | 0.89383709 | 0.90784790 | 0.87982629 |
| N · Equally provisioned independent Astra Max | 0.89374752 | 0.90769301 | 0.87980203 |
| M · Current ranked memory | 0.89430139 | 0.90742447 | 0.88117832 |
| X · Original ranked memory over the full expanded KB | 0.89432195 | 0.90745782 | 0.88118609 |

Higher is better. K versus U isolates the effect of providing evidence under a shared implementation catalogue and training diagnostic, subject to author sampling variation. The other rows give historical context. N uses an independent challenger written from scratch. X and M use preassigned blocks. M is an additional descriptive reference outside the advancement rule. Relative to N, K won six tasks, tied three and lost five. K gained 0.000024 in GR but lost 0.000118 in DNN. Omitting one task at a time moved the overall K minus N difference between −0.000138 and +0.000054. Compared with X, K lost 0.000621 overall. A single task, Intent Blend, lost 0.008947 on average.

This is an exploratory analysis of familiar validation data. Every reported value above measures public validation of the retained model. The [earlier private study](../expanded_ranked/README.md) scored X at 6.081 Instinct points versus 5.273 for N with an adjusted p-value of 0.129. No new private panels were used. No statistically significant improvement has been demonstrated.

## Why the primary contrast was small

Both authors chose the same operator in 38 pairs, compared with 26 in the [previous comparison](../matched_library/README.md). Every selected block passed both relevance checks. All identical reviewer inputs shared the same decision within each draw. The four divergent choices were as follows.

| Task and draw | Without reflection | With reflection | Retained gap |
| --- | --- | --- | ---: |
| DNN Distinctiveness, 3 | Pooled spread residual | Original backup after considering center distance | −0.00006002 |
| DNN Substitutes, 3 | Shared error magnitude cross | Symmetric error cross | −0.00008524 |
| GR Follow Through, 1 | Boundary transition pointer | Destination tail residual | 0 |
| GR Follow Through, 3 | Destination tail pointer | Boundary transition pointer | 0 |

On both Follow Through histories the earlier model held its lead. On Distinctiveness the residual won for U while K kept edit three. On Substitutes the direct block won for U while K kept edit one. Overall, 18 of U's sixth experiments and 16 of K's survived the validation lock. The primary mean gap was zero on draws one and two and −0.00001038 on draw three. Omitting any task left the primary gap between −0.00000373 and −0.00000153. Only two task means changed. Even a unanimous shift on two tasks has a minimum two-sided exact signed-rank p-value of 0.5.

## What the researchers saw

The two researchers shared three archived Astra Max planning draws per task. We replayed the opening plan-aware query, recall and reflection for K against the expanded directory, including all 700 mechanism records. After four released edits each author saw the last two untrained plans, public history, identical code and descriptions for all 24 reviewed blocks in its family, and a table of training-only measurements. K also saw the reflection and paper anchors. Every option had a retained anchor. Authors could abstain. A paper supports an ingredient of a proposed implementation. Its actual performance is a local experiment.

For each standalone model the host measured the scoring layer on four batches of 64 training rows. The author saw the initial ranking credit, mean credit under paired positive and negative perturbations, agreement between batches and a priority heuristic combining mean and agreement. The host used three fixed initializations and kept no directions. This added 25,200 forward passes across the 14 tasks, shared across all draws and arms. No fitted score, validation result from an untried proposal or additional memory call entered these summaries.

We collected 84 fresh adaptations using six independent GPT-6.3 Astra Max contexts, one per arm and draw. A separate blinded screener judged the code, problem, plans and operation. A blind reviewer ranked both attachments against the original backup. Each stage had 46 distinct requests across draws. Of those, 37 matched a previous request byte for byte within that draw and reused its response. Nine new requests at each stage were judged by Astra Max in separate batches by draw and stage. Related requests could appear in a batch. Neither the screen nor the vote saw training summaries, author rationale or evidence identifiers.

We froze every sixth choice before new measurements. The archived first five edits stayed fixed. The official validation seeds were 209 and 331. Of 84 sixth attempts, 26 reused an identical archived N or X measurement. The other 58 needed 18 distinct program measurements, each with both seeds. All completed. The official lock retains the highest validation score. We averaged seeds, then three paired draws per task, then tasks equally. The tie tolerance is 10⁻¹². Repeated tasks, plans and programs make draws correlated. Compute and context length vary by policy.

## Where the improvement was lost

**87.7% of the available gain was outside K's shortlist.** We froze all 84 choices before evaluating 49 possible last edits for each history. These were the 24 blocks alone, the same 24 on the leader after edit four and Max's original backup. The full search considered even potentially irrelevant options. Its upper bound benefits from selecting the best result on the same data used for reporting. It required 891 additional two-seed measurements after reusing 55 matching measurements. All 2,058 six-edit paths completed without errors. No live researcher could see those results.

| Public validation | K chosen | Best in K menu | Best of 49 | Gap outside menu | Gap at vote |
| --- | ---: | ---: | ---: | ---: | ---: |
| All 14 | 0.89370075 | 0.89398693 | 0.89602750 | 0.00204057 | 0.00028618 |
| DNN | 0.90757532 | 0.90759475 | 0.91018720 | 0.00259244 | 0.00001943 |
| GR | 0.87982618 | 0.88037910 | 0.88186780 | 0.00148870 | 0.00055292 |

The menu omitted the strongest option on 37 of 42 histories. A better final vote was possible on 12 histories. Both problems can occur together. Only once did K train the best option in the entire set. A perfect vote on the actual K menus would still have fallen short of X. The full set had room above N on all 14 task means and above X on 13. The independent arm had almost identical losses outside the menu (0.00203903) and at the vote (0.00028426).

In an exploratory check, the priority statistic correctly ordered 86.1% of pairs of standalone models on average within tasks. It ranked a top-three model first on 12 of 14 tasks, but identified the best standalone model only three times. Validation ties were excluded and priority ties earned half credit. More importantly, **38 of the 42 best sixth edits were residuals on the earlier leader**. The diagnostic measured standalone behavior. This mismatch is a reason to study complementarity to the current model before choosing a block.

### Why the best-looking readout can lose

**GR Intent Blend.** Both researchers chose the residual version of `B75e25466fb` in all three draws. It uses one Gaussian pointer to choose a group from satisfaction and another to choose a slot from dwell. Its weights adjust concentration around each signal. It started with 0.8390 training credit and the highest priority, 0.8454. The actual retained validation mean was 0.86232. A perfect vote within the same three choices could have taken the standalone block at 0.86554.

The second-ranked block by training priority, `B3d21301814`, started at only 0.2287 training credit. It can learn the relative importance of a visit's raw signal and its order among competing visits. For example, a large gap between the first and second dwell times looks different to a magnitude feature than a near tie, while win counts give them the same order. The layer can learn from both. This standalone architecture reached 0.87127. About 0.00321 of the gap came from the final vote and another 0.00573 from leaving this block out of the menu. The previous X workflow had offered this block directly.

**DNN Scarcity.** Both researchers selected `Bc20bad3e3c`, which adjusts attribute gaps for the mass of nearby rivals. The reviewer took the residual on the earlier leader. It scored 0.81158, the best result inside that shortlist. A residual using `B579805d238` scored 0.82064 in hindsight. This block separates the weakest requirement margin from the mean of the remaining margins. It ranked fifth by the standalone diagnostic and came from a different design context. Its measured success does not establish a valid scarcity mechanism. The exhaustive analysis admitted off-topic blocks that the live screen might reject.

These examples suggest comparing **what a block can learn** with the features the leader already uses. Initial rank credit alone favors models that start close to a plausible answer. It says little about whether a correction adds a useful independent direction to a trained model.

## How to read and check the data

| File | Unit and contents |
| --- | --- |
| [profiles.csv](profiles.csv) | One task and standalone block. Training diagnostics at full precision. Author prompts round to seven decimal places. |
| [choices.csv](choices.csv) | One decision per new arm, task and draw. Implementation label, paper reference, admitted programs, selected attachment and reason. |
| [runs.csv](runs.csv) | The 84 new six-edit runs and 84 archived N and X controls. The `seed` columns refer to edit six. The `score` columns refer to the model actually kept. |
| [census.csv](census.csv) | One possible sixth edit. Each history has 49 options. `raw` is the sixth model's mean score. `retained` includes the option to keep an earlier model. `leader` is the trial number after four edits, including two supplied trials. `edit` is the selected edit, where 0 denotes the incumbent. |
| [pairs.csv](pairs.csv) | One task and draw. `K_menu` is the best retained score in K's actual menu. `K_outside` is the gap from that score to the best of 49. `K_vote` is the remaining gap to the actual score. `best_block` gives a single maximizing choice. Ties prefer the backup and then label order. |
| [tasks.csv](tasks.csv), [groups.csv](groups.csv) | Averages by task, family, draw and overall. `room_A` measures the best of 49 minus arm A. A historical policy can use an implementation outside this set. Counts use positive differences above 10⁻¹². |
| [omit.csv](omit.csv) | Task-weighted contrasts after dropping each task in turn. |
| [signals.csv](signals.csv) | Exploratory within-task ordering of standalone fits by training priority. |

From the repository root, these checks use Python's standard library.

```bash
python -S -m examples.researchers.results.readout.verify
python -S -m unittest tests.test_readout_results
```

The verifier checks the historical prefixes, validation seeds, cache identities, decisions and selected models. It recomputes all reported summaries from the public tables. With the CPU dependencies installed, run `python -m unittest tests.test_readout_proxy` to check perturbations, approvals, training-only access and isolation. The separate replay archive includes original packets, program sources, held decisions, the fork index and recorded evaluations. Its full replay checks the file manifests, regenerates the training summaries and reconstructs each official lock. Checksums detect altered files. They do not provide an independent timestamp.
