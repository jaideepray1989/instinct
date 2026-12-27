# How should a 142M decoder spend an extra vocabulary table’s worth of weights?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-q04`

## Problem

A roughly 142M-parameter dense decoder reads token vectors from a vocabulary table and reuses that table to score the vocabulary with a single softmax. The decoder stack is fixed, but the embedding lookup and language-model head can be redesigned before pretraining.

**Objective** · Reduce final next-token negative log-likelihood on held-out examples drawn from the pretraining mixture.

### Constraints

- Keep the tokenizer, vocabulary, residual width, decoder stack, data order and roughly 5.7B training tokens fixed.
- The parameter allowance is roughly the size of one additional vocabulary table, with up to two vocabulary projections per prediction. Compare quality at equal tokens, not equal training FLOPs.

## Measured results

Averaging inputs from two vocabulary tables and mixing their output probabilities by input token reduced loss from 2.8069 to 2.7868 nats per token versus one shared table.

- **Metric** · final held-out next-token negative log-likelihood (nats per token)
- **Comparison** · Head-to-head comparison
- **Effect** · nats per token reduced vs. the one-table tied-softmax baseline

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | 142.47M dense decoder with one tied input/output vocabulary table and standard softmax | 2.8069 | — |
| A | Two softmax contexts with one tied vocabulary table | 2.8239 | -0.017 |
| B | Single tied sigmoid-weighted softmax | 2.7992 | +0.0077 |
| C | Two sigmoid-weighted softmax contexts | 2.7974 | +0.0095 |
| D | Independent embedding and scoring tables | 2.8132 | -0.0063 |
| E | **Two input-tied vocabulary tables with a token-conditioned output mixture** · Winner | 2.7868 | **+0.0201** |

**Limits** · Matched token budget and backbone, not matched FLOPs or parameter counts across every arm. This is a single-seed run with one common optimization recipe and no per-head tuning. Effects are calculated from Table 3's rounded absolute cells; its separately rounded delta column can differ from direct subtraction by 0.0001. Do not use the separate primary validation windows in Table 1 or the resource-control scores in Table 5. The winner needs two projections for exact scoring and greedy decoding and does not have the lowest LAMBADA perplexity.

## Interventions

### A. Two softmax contexts with one tied vocabulary table

Learn two separate tanh transforms of the current contextual hidden state, score both contexts with the original tied vocabulary matrix and mix the two softmax distributions with a prior computed from that contextual state.

*Source row* · v2 Table 3, MoS (K=2), Validation Loss.

### B. Single tied sigmoid-weighted softmax

Keep one tied vocabulary matrix and one logit vector; form each unnormalized probability weight as exp(logit) times sigmoid(logit), then normalize across the vocabulary.

*Source row* · v2 Table 3, Sigsoftmax, Validation Loss.

### C. Two sigmoid-weighted softmax contexts

Use two tanh-transformed contextual hidden states and one shared tied vocabulary matrix; normalize each branch using exp(logit) times sigmoid(logit), then mix the two distributions using a hidden-state-dependent prior.

*Source row* · v2 Table 3, MoSS (K=2), Validation Loss.

### D. Independent embedding and scoring tables

Replace the shared weight with separate, independently learned input-lookup and output-scoring matrices while retaining one ordinary softmax.

*Source row* · v2 Table 3, Untied head, Validation Loss.

### E. Two input-tied vocabulary tables with a token-conditioned output mixture

Average the two learned rows for each input token, and use both of those same tables separately to score the same final hidden state. Softmax each logit vector independently before mixing the probabilities with a learned scalar gate that depends only on the current input token, not on its contextual state.

*Source row* · v2 Table 3, onóna, Validation Loss.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Use two distinct vocabulary tables, use a token-identity-only prior, or normalize both branches with sigmoid-weighted softmax.
- **B** · Use independent sigmoids without normalization, gate two output distributions, or use ordinary softmax with temperature only.
- **C** · Use plain softmax for each context, a single sigmoid-weighted softmax, or two separate scoring tables.
- **D** · Reuse either scoring matrix in an averaged input embedding or use a two-component output mixture.
- **E** · Average or gate logits before one softmax, use two hidden-state transforms on one shared matrix, or add a second table only at the input or only at the output.

</details>

## Study details

- The matched 142M dense head comparison in Table 3 reports validation loss of 2.8069 for the one-table standard, 2.8239 for MoS, 2.7992 for Sigsoftmax, 2.7974 for MoSS, 2.8132 for the untied head and 2.7868 for the twin tied-table probability mixer.
- All six are pretrained from scratch on the same 5.699B tokens with the same data order, seed, initial decoder and original input table, optimizer schedule, two H100s and 1,024-window validation sample. Standard has 142.47M weights; both the untied and winning alternatives have 181.10M to the table's precision.
- Table 6 separately tests input averaging alone and output mixing alone. The two-table design using both changes is best within that factorial grid as well; the Table 3 effects do not attribute the whole gain to either change in isolation.

## Sources

- [onóna: Twin Embeddings with Tied Unembeddings](https://arxiv.org/html/2611.10556v2) · 2026-11-07
  - ArXiv v2 (2026-11-13), §2.2 Eqs. 4–6, §3.3 Table 3, 142M Dense, Validation Loss column; Appendix B, Alternative output layers and their implementation; §4.2 Table 6 for reused checkpoints.
- [Publication record](https://arxiv.org/abs/2611.10556)
- [Case prompt](../../../archive/slm/data/cases.jsonl#L5) · [Answer key](../../../archive/slm/data/answers.jsonl#L5)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[← slm-q03](slm-q03.md) · [All cases](../../README.md) · [slm-q05 →](slm-q05.md)
