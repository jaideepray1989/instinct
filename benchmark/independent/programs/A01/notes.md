# Wave 2 validation

Trial 1 was the independent first-round winner for each task. Trial 4 lowered the popularity prior and favored forward and recent links. Trial 5 put more weight on shared reviewers, especially those with fewer reviews. Trial 6 amplified weak graph links, gave more weight to reverse and same-day links, and rewarded strong agreement between title and description. All three kept a learned residual.

Trial 4 improved validation NDCG@10 for all three Music models. Trial 5 improved the Instruments DNN and came closest to trial 1 for the other two Instruments models. Keep trial 1 for Instruments GR and SLM. Trial 6 did not win a task.

| Task | Trial 1 | Trial 4 | Trial 5 | Trial 6 |
|---|---:|---:|---:|---:|
| Instruments GR | **0.063053** | 0.060944 | 0.062908 | 0.060572 |
| Instruments SLM | **0.064987** | 0.062626 | 0.063921 | 0.063816 |
| Instruments DNN | 0.061335 | 0.059867 | **0.062580** | 0.061990 |
| Music GR | 0.106703 | **0.109140** | 0.103245 | 0.106620 |
| Music SLM | 0.105412 | **0.108529** | 0.102128 | 0.106584 |
| Music DNN | 0.105660 | **0.109026** | 0.102272 | 0.106510 |

These comparisons measure combined changes. They cannot isolate the effect of individual weights or establish test performance.
