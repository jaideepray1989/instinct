# L06 validation

Mean NDCG@10 across the six tasks rose from 0.070203 at baseline to 0.082668 after wave 1 and 0.085128 after wave 2. The last figure uses the best validation trial for each task. No test scores were available.

The auxiliary results favored normalized directed counts on both datasets. Recent counts helped more on Patio, and popularity alone varied by dataset. I first compared a directed blend, a blend that emphasized shared reviewers, and a blend that emphasized text and popularity. Trial 2, the shared-reviewer blend, led all six tasks. The third blend was competitive only on Instruments.

In wave 2 I reduced the neural weight and compared heavier graph weighting with domain-specific prior weights and pooling the edge counts before taking the logarithm. Trial 6 pooled counts and led on Music and Instruments GR. Trial 5 gave popularity more weight on Instruments and led on SLM and DNN. These trials varied multiple weights together, so the scores cannot isolate individual effects.

| Domain | GR | SLM | DNN |
| --- | --- | --- | --- |
| Instruments | 0.0632770 (6) | 0.0635676 (5) | 0.0625450 (5) |
| Music | 0.1074423 (6) | 0.1071029 (6) | 0.1068347 (6) |
