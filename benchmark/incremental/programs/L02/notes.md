# L02 validation

The best mean NDCG@10 across six tasks rose from 0.068366 at baseline to 0.080271 after wave 1 and 0.082409 after wave 2.

The Patio pilot favored centered descriptions. Its same-day and graph additions had mixed or negative effects. I tested descriptions in all three initial proposals and pooled overlapping edge counts before taking one logarithm in trials 2 and 3. Trial 2, with stronger neighborhood scores and a popularity prior, won on all six tasks. The heavier semantic weighting in trial 3 did worse.

Wave 2 tested stronger shared-reviewer scores (4), more weight on recent directed transitions and agreement with other links (5), and a larger popularity prior (6). Trial 6 won across Instruments. Trial 5 won across Music. Neither domain preferred trial 4. These comparisons involve multiple weight changes and cannot isolate individual effects.

| Domain | Trial | GR | SLM | DNN |
|---|---:|---:|---:|---:|
| Instruments | 6 | 0.0588102 | 0.0573834 | 0.0575940 |
| Music | 5 | 0.1074070 | 0.1066354 | 0.1066269 |

All scores are validation results. Test performance is unknown.
