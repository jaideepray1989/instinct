# How can eight H100s train a causal decoder faster on 64K-token sequences?

[Research Proposals](../../README.md) › [Performance](../README.md) › [Small language models (SLM)](README.md) · SLM archive · `slm-p01`

## Problem

You are training a decoder-only language model with about half a billion non-embedding parameters and ordinary causal multi-head attention. The training workload uses 64K original tokens per sequence on eight 80 GB H100s. At that length, attention accounts for a much larger share of step time than on short sequences.

**Objective** · Maximize measured end-to-end training throughput in original input tokens per second.

### Constraints

- Keep hardware, backbone dimensions, causal multi-head attention, tokenizer, data stream and global batch of 524,288 original tokens fixed.
- Keep the original 64K-token workload and all original next-token prediction targets; retraining or changing training computation is allowed.
- Choose a single concrete setting for any size or ratio that defines a proposed change. Optimize timed training throughput, not inferred FLOPs or serving speed.

## Measured results

On eight H100s, projecting each group of eight tokens into one position raised 64K training throughput from 220,400 original tokens per second without compression to 632,000. The timing did not establish 64K quality.

- **Metric** · measured training throughput (thousand original input tokens per second)
- **Comparison** · Head-to-head comparison
- **Effect** · thousand original input tokens per second gained vs. the MHA 1× control

| ID | Intervention | Value | Effect |
|---|---|---:|---:|
| — | MHA 1×, no cross-token compression | 220.4 | — |
| A | **Input-side fixed-block projection, exactly 8:1** · Winner | 632 | **+411.6** |
| B | Input-side fixed-block projection, exactly 2:1 | 331.1 | +110.7 |
| C | Input-side fixed-block projection, exactly 4:1 | 484.6 | +264.2 |

**Limits** · These are sizes of one architecture mechanism, not distinct algorithms. The fixed-block module adds a small parameter overhead and uses a shared-full-block attention construction and a minimally modified training kernel; it is not a compression-only kernel ablation. Data order and token budget are reported for the separate DCLM quality runs, not as a full separate 64K pretraining result. No measured quality, prefill or inference claim at this timing point.

## Interventions

### A. Input-side fixed-block projection, exactly 8:1

Required category: collapse exactly eight consecutive original token embeddings to one trunk position using a learned block projection before the first layer. Preserve original training prediction targets by handling both completed and partially filled blocks. A block size of eight or one-eighth the positions names this factor.

*Source row* · Table 9, 537M / MHA 8× / 64k.

### B. Input-side fixed-block projection, exactly 2:1

Required category: collapse exactly two consecutive original token embeddings to one trunk position using a learned block projection before the first layer. Preserve original training prediction targets by handling both completed and partially filled blocks. A block size of two or half the positions names this factor.

*Source row* · Table 9, 537M / MHA 2× / 64k.

### C. Input-side fixed-block projection, exactly 4:1

Required category: collapse exactly four consecutive original token embeddings to one trunk position using a learned block projection before the first layer. Preserve original training prediction targets by handling both completed and partially filled blocks. A block size of four or one-quarter the positions names this factor.

*Source row* · Table 9, 537M / MHA 4× / 64k.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

Here the exact sequence-length compression factor is a category identifier, not an interchangeable parameter. Credit only a proposal that specifies one tested factor for the tested mechanism (equivalent block size or fraction of remaining positions is fine). An unspecified factor, range or sweep is NONE and earns no gain or win credit.

These examples do not qualify for the corresponding intervention.

- **A** · Reject an unspecified factor, a range or sweep, any factor other than eight, or an 8× change only to KV heads, hidden width, tokenizer or output rate.
- **B** · Reject an unspecified factor, a range or sweep, any factor other than two, or changing only KV heads, hidden width, tokenizer or output rate.
- **C** · Reject an unspecified factor, a range or sweep, any factor other than four, or changing only KV heads, hidden width, tokenizer or output rate.

</details>

## Study details

- At the 537M scale and a 64K original-token sequence length, directly measured training rates are 220.4, 331.1, 484.6 and 632.0 thousand original tokens per second for the no-compression control and the 2:1, 4:1 and 8:1 variants, respectively.
- Each timing uses eight 80 GB H100s and 524,288 original tokens per batch, with the same distributed training setup, gradient checkpointing and loss implementation. All rows retain ordinary multi-head attention.
- The winning rate is 2.87 times the control. The paper's quality evaluation is separate and does not establish retained quality at the 64K timing point.

## Sources

- [Shorter Sequences, Faster Models: Sequence Length Compression as a Stackable Primitive for LLM Training and Inference](https://arxiv.org/pdf/2612.02368) · 2026-12-01
  - ArXiv v1 cover; §§3.1–3.2 mechanism, §5.3 and Fig. 5 training throughput; App. C timing protocol and App. D Table 9, 537M non-embedding parameters, 64k column, MHA 1×/2×/4×/8× rows; §5.1 Table 2 and §6 for separate quality scope.
- [Case prompt](../../../archive/slm/data/cases.jsonl#L3) · [Answer key](../../../archive/slm/data/answers.jsonl#L3)

The [SLM IdeaBench README](../../../archive/slm/README.md) specifies Apache 2.0 for code only. Redistribution rights for the case data remain unconfirmed.

---

[← p11-activation-swapping](p11-activation-swapping.md) · [All cases](../../README.md) · [slm-p02 →](slm-p02.md)
