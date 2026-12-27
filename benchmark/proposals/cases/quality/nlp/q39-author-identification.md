# How can a classifier tell three horror authors apart from a single sentence?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Text classification](README.md) · Original archive · `q39-author-identification`

## Problem

MLE-bench task: decide which of three classic horror writers wrote a sentence, scored by log loss. The current solution stacks TF-IDF features of word 1-2-grams and character 2-5-grams and fits a single logistic regression with C = 1.0. Its log loss of 0.432 is about the middle of the old leaderboard. Standard pretrained weights may be downloaded.

**Objective** · Lower the test log loss.

### Constraints

- One run, stopped after 15 minutes.

## Measured results

Training a second model on out-of-fold predictions from several sparse text models cut test log loss by 0.1221 versus one logistic regression in the 15-minute runs.

- **Metric** · log loss
- **Comparison** · Each change compared with its control
- **Effect** · log loss reduction

| ID | Intervention | Effect |
|---|---|---:|
| A | Tune the regularisation strength | +0.0775 |
| B | **Stack several different simple models** · Winner | **+0.1221** |
| C | Fine-tune a pretrained transformer | -0.6143 |
| D | Average with naive Bayes | +0.0703 |

**Limits** · The transformer result reflects two runs that did not train properly under the time limit; with more time a working fine-tune could win. Two coding agents implemented every idea separately; effects are the mean of both. The competition is old and public, so known tricks predate every model's cutoff. The ideas were written by Claude Fable 5.1 and Kimi K3, which may favour related models.

## Interventions

### A. Tune the regularisation strength

Choose C of the logistic regression by cross-validation, or simply weaken the regularisation.

### B. Stack several different simple models

Train several sparse text models (for example logistic regressions and naive Bayes on word, character and count features), collect out-of-fold predictions and fit a second-level model on them.

### C. Fine-tune a pretrained transformer

Replace the model with a fine-tuned RoBERTa-, DeBERTa- or BERT-class network.

Both implementations failed to learn within the limit (log loss 1.01 and 1.08).

### D. Average with naive Bayes

Add a multinomial naive Bayes model on word counts and average the probabilities with fixed weights.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **B** · Averaging two models with fixed weights.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `"fable_parent_score": 0.4322826399243874, "fable_new_score": 0.3102137121562177`
- `"fable_new_score": 0.3533031633448225`
- `"fable_new_score": 0.3562148122015256`
- `"fable_new_score": 0.3620295139717933`
- `"fable_new_score": 1.0084026533594723`
- `"kimi_new_score": 1.0847442954482787`

</details>

## Sources

- [Can LLMs predict the outcomes of machine learning experiments? (data: autolab-ai/EV-estimation)](https://github.com/autolab-ai/EV-estimation/blob/main/data/implementer_swap.jsonl) · 2026-10-15
  - spooky-author-identification, baseline with score 0.4323
- [Case prompt](../../../archive/original/data/cases.jsonl#L39) · [Answer key](../../../archive/original/data/answers.jsonl#L39)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms. Measurements come from [autolab-ai/EV-estimation](https://github.com/autolab-ai/EV-estimation) ([MIT](../../../../../THIRD_PARTY.md), © 2026 Autolab AI).

---

[← q48-who-said-what](../audio/q48-who-said-what.md) · [All cases](../../README.md) · [q53-emotion-text-rare-classes →](q53-emotion-text-rare-classes.md)
