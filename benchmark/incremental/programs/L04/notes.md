# L04 validation

Pooling reviewer links before log compression gave the best first-wave result on all six tasks. Mean validation NDCG@10 rose from 0.0696722 at baseline to 0.0794791 in trial 2.

The Patio pilot favored centered descriptions and showed mixed results for adding overlapping links. Trial 1 added descriptions, category and brand to the baseline. It helped more on Music. Trial 2 combined the underlying edge weights before taking one logarithm, reduced the neural weight and raised the popularity weight. Trial 3 emphasized text and time decay and fell below baseline on average.

Wave two varied how the links were combined. Trial 4 gave shared reviewers more weight and won all Instruments tasks. Trial 5 stressed recent links and descriptions. Trial 6 compressed directed and shared links separately and narrowly won Music SLM. Several weights changed together, so these results cannot isolate individual feature effects.

| Domain | GR | SLM | DNN |
| --- | --- | --- | --- |
| Instruments | 4 (0.0554253) | 4 (0.0570385) | 4 (0.0560603) |
| Music | 2 (0.1066110) | 6 (0.1031315) | 2 (0.1044738) |

The selected mean was 0.0804567. Trial 4 alone averaged 0.0801862. The small Music margins need independent test data for confirmation.
