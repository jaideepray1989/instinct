# L13 validation notes

The Patio pilot favored centered descriptions, but standalone graph and same-day additions gave mixed results. Trial 1 added centered descriptions to the baseline. It helped all Music models and only the Instruments DNN. Trials 2 and 3 pooled the overlapping pair signals before taking the logarithm. Trial 3 gave more weight to shared reviewers and less to the neural and text scores. It led all six tasks in wave 1.

Trial 4 emphasized the reviewer graph. Trial 5 gave more weight to popularity and scored below trial 3 on all six tasks. Trial 6 applied separate log smoothing to the graph and the directional mixture. Several weights changed together, so these results do not isolate individual effects.

| Task | Baseline | Winning trial | Validation NDCG@10 |
|---|---:|---:|---:|
| Instruments GR | 0.0461005 | 3 | 0.0566784 |
| Instruments SLM | 0.0518221 | 3 | 0.0572995 |
| Instruments DNN | 0.0453687 | 6 | 0.0572271 |
| Music GR | 0.0949518 | 3 | 0.1027042 |
| Music SLM | 0.0891052 | 4 | 0.1026132 |
| Music DNN | 0.0910727 | 6 | 0.1026486 |

The unweighted mean rose from 0.069737 at baseline to 0.079477 after wave 1 and 0.079862 after per-task selection across both waves. These scores are for validation only.
