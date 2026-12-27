# How can a linear head with fixed channel scaling and shifting run faster?

[Research Proposals](../../README.md) › [Performance](../README.md) › [CPU kernels and inference](README.md) · OSS experiments · `oss-p011`

## Problem

An inference head applies fixed channel-wise scaling and shifting to a batch of 1,024 vectors of width 128, then projects to 48 outputs. It currently allocates a separate scaled array and shifted array.

**Objective** · Reduce mean process CPU time in microseconds per invocation on the stated input.

### Constraints

- Keep the input intact. Parameters are frozen. One-time preparation of model weights is allowed.
- Use one CPU thread. Preserve outputs to floating-point tolerance.

## Measured results

With **Fold into weights**, mean CPU time per call fell from 504.61 µs to 393.54 µs. This intervention ranked first or tied for first in 9 of 9 paired observations.

**Metric** · CPU microseconds per call (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Two affine temporaries | 504.613 | — |
| A | Temporary reuse | 488.622 | +15.99 |
| B | **Fold into weights** · Winner | 393.536 | **+111.077** |

**Limits** · The synthetic inputs are dense. The result assumes fixed statistics and no intervening nonlinearity.

## Interventions

### A. Temporary reuse

Add the shift in place to the temporary scaled input before projection.

### B. Fold into weights

Multiply weight rows by channel scales and precompute the projected shift, adding it after the multiply.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Mutating the incoming array.
- **B** · Folding through a nonlinear activation.

</details>

## Paired observations

Warm up and compare outputs first. Rotate order over 9 rounds and average within each timed batch. Calls per batch in baseline and label order [7, 8, 10]. Repeat identical prebuilt inputs after warm-up. Synthetic arrays use NumPy generator seed 942.

Times are in microseconds per call, rounded to three decimal places. Hardware and software details are in the [release record](../../../oss/data/release.json).

| Round | Baseline | A | B |
|---|---:|---:|---:|
| 1 | 508.328 | 487.11 | 395.242 |
| 2 | 501.861 | 487.708 | 392.291 |
| 3 | 504.523 | 488.513 | 391.984 |
| 4 | 512.464 | 491.006 | 394.537 |
| 5 | 502.147 | 486.944 | 394.854 |
| 6 | 504.981 | 488.074 | 392.605 |
| 7 | 500.573 | 487.657 | 393.4 |
| 8 | 501.62 | 487.351 | 392.524 |
| 9 | 505.017 | 493.239 | 394.384 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/runtime.py#L424-L448) · `runtime.py` · `fold` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L98)
- [Case prompt](../../../oss/data/cases.jsonl#L98) · [Answer key](../../../oss/data/answers.jsonl#L98)

---

[← oss-p010](oss-p010.md) · [All cases](../../README.md) · [oss-p012 →](oss-p012.md)
