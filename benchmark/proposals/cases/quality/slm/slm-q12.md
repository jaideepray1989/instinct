# How can a recurrent model recall facts after reading a million tokens?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-q12`

## Problem

A pretrained 1.3B gated-delta language model must answer literal lookup questions about a stream of roughly one million tokens. The question is not known while the stream is being read. In the reference implementation the model reads the stream once, carries only its usual fixed-size recurrent state, then answers from that state.

**Objective** · Improve the mean accuracy across six retrieval tasks covering single and multiple needles, keys, values and queries at one million input tokens.

### Constraints

- Keep the pretrained backbone and tokenizer fixed. Auxiliary state and lightweight adaptation are allowed; replacing the sequence mixer or retraining its weights is not.
- Use the same full original input, no future question during ingestion, and the same greedy answer-scoring protocol.
- Do not bring in a separate neural retriever or reader. Any adapter training must use a small separate general question-answering corpus, not the retrieval test tasks.

## Measured results

Saving short passages and replaying one relevant passage through the frozen decoder raised mean retrieval accuracy at one million tokens from 1.7% with recurrent state alone to 59.8% on six synthetic tasks.

- **Metric** · mean RULER needle retrieval accuracy across six tasks at 1M tokens (%)
- **Comparison** · Head-to-head comparison
- **Effect** · percentage-point increase vs. plain frozen recurrent inference

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | Frozen 1.3B Gated DeltaNet, ordinary recurrent state, no replay or adapters | 1.7 | — |
| A | **Native sparse span archive and replay with frozen readout** · Winner | 59.8 | **+58.1** |
| B | Adapt the recurrent reader without any replay | 1.7 | 0 |
| C | Native sparse span replay with low-rank read-stage adaptation | 58.4 | +56.7 |

**Limits** · These are four observed combinations, not the sum of separate effects. The 1.4-point lead over the adapted replay arm is a point estimate on the synthetic retrieval suite. It does not show adapters generally hurt: on the same paper's LongBench subset, read adaptation often helps. The paper's 70.3% headline uses two notes and is not the score keyed here. The sparse archive grows with stream length even though the backbone state does not.

## Interventions

### A. Native sparse span archive and replay with frozen readout

While ingesting the stream, save short original text spans selected using the backbone's own features before the question is known. Use native layer/head query features to address and vote on the notes, then reprocess the selected span through the same frozen decoder from its retained state before answering. Keep the reader unadapted.

*Source row* · Table 4, w/ NoteBank, RULER @ 1M, Frozen column, top-1 replay.

### B. Adapt the recurrent reader without any replay

Train rank-8 low-rank adapters in selected decoder layers to improve answer readout from the ordinary recurrent state, keeping the pretrained weights and context ingestion unchanged and no span archive or replay at inference.

*Source row* · Table 4, w/o NoteBank, RULER @ 1M, LoRA column.

### C. Native sparse span replay with low-rank read-stage adaptation

Build the native-feature archive with the frozen backbone before the question arrives, retrieve a short span from it using native query features, and replay that span through the decoder. Train rank-8 adapters that are switched on only for replay and the subsequent question/answer pass, not for archiving or routing.

*Source row* · Table 4, w/ NoteBank, RULER @ 1M, LoRA column, top-1 replay.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Save only hidden states, choose material with knowledge of the future question, retrieve from external documents, use a separate encoder or lexical index, or add a trained replay adapter.
- **B** · Add token replay, train a separate reader, or make full-model weight updates.
- **C** · Add only fixed-model replay without an adapter, train a memory router, or apply adaptation to the ingest and addressing passes as well.

</details>

## Study details

- The same 1.3B Gated DeltaNet checkpoint scores 1.7% without replay with either the frozen or adapted reader. With one archived note replayed, it scores 59.8% unadapted and 58.4% with LoRA.
- The six-task mean uses 100 fixed items per task at the target input length and the same greedy evaluation protocol. The short-note setup writes at most two notes per completed 512-token chunk, with 64 tokens per note; Table 4 replays at most one note.
- The paper trains the two adapter controls separately with matching adaptation data and budget. The setup uses 2,400 short-answer examples, under 9.3M tokens, and leaves the 1.3B pretrained weights frozen.

## Sources

- [History Replays Itself: Unleashing Long-Context Capability in Linear Attention](https://arxiv.org/html/2610.15715) · 2026-10-11
  - §3.2, §6.3 Table 4, RULER @ 1M (both memory-access rows, Frozen and LoRA columns); Appendix B.4 and C.1–C.4.
- [Publication record](https://arxiv.org/abs/2610.15715)
- [Case prompt](../../../archive/slm/data/cases.jsonl#L13) · [Answer key](../../../archive/slm/data/answers.jsonl#L13)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[← slm-q11](slm-q11.md) · [All cases](../../README.md) · [slm-q13 →](slm-q13.md)
