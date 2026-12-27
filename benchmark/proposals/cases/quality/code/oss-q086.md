# Which text features identify the source package of a Python snippet?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Code models and tooling](README.md) · OSS experiments · `oss-q086`

## Problem

A triage model assigns short Python fragments to one of five ML subpackages. A linear SVM uses lowercased word TF-IDF with a two-character minimum. The fragments mix identifiers and operator tokens.

**Objective** · Improve macro F1 for the originating package on new modules.

### Constraints

- Keep the linear SVM and TF-IDF weighting fixed.
- Use only the 80-token fragment. Filenames and import graphs are unavailable.

## Measured results

With **Character shingles**, mean macro F1 rose from 0.62894 to 0.65578. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · macro F1 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Lowercase word unigrams | 0.628944979 | — |
| A | **Character shingles** · Winner | 0.65578343 | **+0.026838451** |
| B | Word pairs | 0.618942346 | -0.010002633 |
| C | Code token vocabulary | 0.614065375 | -0.014879604 |

**Limits** · The same library supplies all folds. The answer key says the leader varies by fold. The recorded scores below put character shingles first in all three folds, with a smaller margin in the third.

## Interventions

### A. Character shingles

Use contiguous character n-grams of lengths 3 through 5 across the joined fragment.

### B. Word pairs

Add word bigrams to default word unigrams.

### C. Code token vocabulary

Use case-sensitive word tokens including one-letter names and separate non-space punctuation characters.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Shingles restricted to word boundaries.
- **B** · Bigrams alone.
- **C** · Lowercasing or filtering punctuation.

</details>

## Paired observations

Use 30 Python modules in scikit-learn 1.8.0. Within each of five packages, hold out file positions f and f+3 (zero based) for f=0,1,2. Train on the other 20 files. Take disjoint 80-token chunks of names and operators, drop the tail and fit a fresh vocabulary and LinearSVC per fold.

| Fold (f) | Baseline | A | B | C |
|---|---:|---:|---:|---:|
| 0 | 0.63710451 | 0.675785118 | 0.642154253 | 0.637993026 |
| 1 | 0.626636574 | 0.664667849 | 0.625905076 | 0.617203272 |
| 2 | 0.623093853 | 0.626897324 | 0.58876771 | 0.586999826 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/code.py#L580-L614) · `code.py` · `topic` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L86)
- [Case prompt](../../../oss/data/cases.jsonl#L86) · [Answer key](../../../oss/data/answers.jsonl#L86)

---

[← oss-q085](oss-q085.md) · [All cases](../../README.md) · [oss-q087 →](oss-q087.md)
