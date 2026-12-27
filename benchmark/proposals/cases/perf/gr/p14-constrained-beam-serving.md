# How can constrained beam search serve more catalog queries at the same latency?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Generative retrieval and recommendation (GR)](README.md) · Original archive · `p14-constrained-beam-serving`

## Problem

A generative retrieval service for candidate search runs an LLM on one H200 with SGLang. It reads a long prompt and returns a ranked list of catalogue ids through very wide beam search; each id is only a few tokens. Valid ids are enforced by a Python logit processor that masks the full vocabulary at every step. The engine's attention treats each beam as an independent sequence. Within a p95 of 1.2 s the server sustains only about three requests per second.

**Objective** · Raise throughput at the same latency.

### Constraints

- Same model and checkpoint.
- Same beam width; results must stay equivalent.

## Measured results

Reading the shared prompt once per group of beams raised closed-loop throughput by 152% over the baseline without changing token filtering. The measurements came from different builds.

- **Metric** · closed-loop throughput
- **Comparison** · Each change compared with its control
- **Effect** · % throughput when added alone

| ID | Intervention | Effect |
|---|---|---:|
| A | **Share the prompt read across beams** · Winner | **+152** |
| B | Score only valid next tokens | +21 |

**Limits** · The post says these rows come from different builds, so this is not a same-build ablation. On its second workload the two are equal (1.50x each).

## Interventions

### A. Share the prompt read across beams

Make decode attention read the common prompt's KV once for a group of beams (shared-prefix or shared-context attention) instead of once per beam.

### B. Score only valid next tokens

Move the catalogue trie into the model/engine and compute logits only for allowed ids, dropping the Python full-vocabulary mask.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Only caching the prompt prefix between requests.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `Trie-Head alone gives 1.21× closed-loop throughput, shared-context attention alone 2.52×, and both 4.23×`

</details>

## Sources

- [Generative Retrieval in SGLang: Production-Scale Constrained Beam Search](https://www.lmsys.org/blog/2026-12-11-sglang-generative-retrieval) · 2026-12-11
  - Results section
- [Case prompt](../../../archive/original/data/cases.jsonl#L68) · [Answer key](../../../archive/original/data/answers.jsonl#L68)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← p08-recommender-grpo-step](p08-recommender-grpo-step.md) · [All cases](../../README.md) · [p12-serverless-cold-start →](../llm/p12-serverless-cold-start.md)
