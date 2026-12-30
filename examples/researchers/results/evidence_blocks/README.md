# From reflected evidence to a trainable operator

The [previous workflow](../early_ranked/) chose between structural hypotheses indexed by task. In the [new agent](../../evidence_blocks/), each retained mechanism can enable a reviewed operator. The task ID plays no role in that choice. Memory still provides just `recall` and `reflect`. All code, ranking and fallback decisions live in the researcher.

## Does the evidence change the menu?

We replayed 42 public plan pairs from the [sixth-edit study](../signal_ranked/) through the original reader decisions. The replay checks the actual questions, directory, evidence and reflection, then stops before adaptation. A matching operator was available in **39 of 42** cases. The implementation was built with these reflections in view. This is a coverage diagnostic on development data.

| Family | Public openings | No option | One option | Two options |
| --- | ---: | ---: | ---: | ---: |
| DNN | 21 | 3 | 14 | 4 |
| GR | 21 | 0 | 13 | 8 |
| ALL | 42 | 3 | 27 | 12 |

On GR Comeback, draw one retained both `gh-copy-pointer` and `gh-copy-scatter`. The first scores visit positions using the final event as the query. The second adds the probability of each visit to the corresponding item, including all repeats. Draw two retained only the first of these records. On DNN Catalog Center in draw one, recall found two matching records but reflection discarded both. The primary paper alone cannot enable either implementation. The researcher consequently keeps the independent drafts. This also occurred in draws one and three on Substitutes.

Only 19 of the library's 700 records currently have reviewed code. Those 19 all appeared in the saved reflections. A record may be a local adaptation of a published idea. Its provenance includes that distinction, its scope, the cited source, the verified paper anchor and the fingerprint of the generated program. The [opened menus](admission.csv) show which sources were retrieved, retained and implementable.

## Does the operator run?

We tested each of 11 DNN and eight GR operators on all seven public inputs in its family, both as a standalone model and as a correction to the incumbent. All [266 probes](probes.csv) passed. The smallest measured maximum absolute readout gradient for a random relative score contrast was 0.000402. The largest absolute discrepancy after relabeling was below 0.0000005. These are numerical checks, with no training or task labels.

- An additive constant shared by all logits cannot change the ranking. The gradient check removes the per-example mean before measuring sensitivity of the readout.
- A residual with a zero initial gate can hide symmetry errors. After activating the gate on a disposable model, the probe permutes the slate or independently renames group and slot IDs. Only the new branch must respect identity renaming because an existing parent can learn catalog identities.
- The workflow tests include a scripted six-edit public run. They also cover changing only the reflected ID, withdrawing the paper, changing the expected record fingerprint, rejecting the plan, abstaining at ranking, and a challenger regressing on one validation seed.

Neither admission nor a passing probe predicts a private score. The two studies reported for [early adaptation](../early_ranked/) and [sixth-edit ranking](../signal_ranked/) evaluated earlier implementations.

## Reproduce

From the repository root in the [CPU environment](../../../../benchmark/autoresearch/README.md#run-an-experiment), run

```bash
python -m unittest discover -s tests -p 'test_autoresearch_evidence_blocks.py'
python -m examples.researchers.evidence_blocks.audit --out /tmp/instinct-probes
```

To reproduce admission, add `--signal-study /path/to/Instinct-Signal/study` after extracting the original public replay archive. The command reads only public plans, directory requests and reader responses from that archive. It does not execute imported archive programs. The optional replay requires the unchanged evidence snapshot.
