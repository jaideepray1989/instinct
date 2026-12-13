# L08 validation

The pilot comparisons favored normalized pair counts in both domains, but differed on recent history. Title similarity helped more on Patio. I pooled overlapping pair counts before taking the logarithm, kept a small standardized neural term, and varied the balance of review links, text, metadata and popularity.

| Mean NDCG@10 across families | Starting model | Best after wave 1 | Best after wave 2 |
|---|---:|---:|---:|
| Instruments | 0.047624 | 0.060387 (1) | 0.062623 (5) |
| Music | 0.091720 | 0.106953 (2) | 0.108448 (6) |
| All six tasks | 0.069672 | 0.083670 | 0.085536 |

Numbers in parentheses indicate the winning proposal for all three families in each domain. The balanced mix led on Instruments in wave 1. In wave 2, more weight on shared reviewers and popularity with a smaller text contribution improved it. Music initially favored shared reviewers. The strongest Music proposal gave ordered pairs more weight while keeping shared reviewers and a modest text contribution. Relying almost entirely on shared reviewers lowered Music scores. Weights varied together, so the comparisons do not isolate individual signals. Results are validation only.
