# How can a classifier stay reliable when its primary sensor drops out?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Tabular models and forecasting](README.md) · OSS experiments · `oss-q041`

## Problem

Two centered instruments measure the same quantity. A logistic model trained with both streams intact heavily relies on the more precise primary instrument. After deployment, about 60% of readings from that instrument are replaced by a reserved zero.

**Objective** · Minimize Brier score across all deployment records.

### Constraints

- Do not change the zero convention or request new labels.
- Use at most two logistic fits and the two existing readings.

## Measured results

With **Fallback model**, mean Brier score fell from 0.17785 to 0.12852. This intervention ranked first or tied for first in 5 of 5 paired observations.

**Metric** · Brier score (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Complete-data logistic regression | 0.17784636 | — |
| A | Training corruption | 0.133652148 | +0.044194212 |
| B | **Fallback model** · Winner | 0.128516173 | **+0.049330187** |

**Limits** · Outages are independent of the process in this simulation and the sentinel is distinguishable from a real measurement.

## Interventions

### A. Training corruption

Randomly zero the primary measurement in 60% of training records before fitting.

### B. Fallback model

Route records with a zero primary reading to a separate backup-only logistic model.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Discarding the primary channel for every record.
- **B** · Averaging both predictions on every record.

</details>

## Paired observations

Simulate 1,300 independent standard normal signals with measurement noise SD 0.1 and 0.5 and outcome log odds three times the signal. Random 70/30 split. Mask 60% in expectation at test only. Paired split seeds 17, 41, 73, 101, 137.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 0.179854557 | 0.131059145 | 0.126459584 |
| 41 | 0.207126559 | 0.138187353 | 0.135574208 |
| 73 | 0.189623518 | 0.136628103 | 0.130279298 |
| 101 | 0.132917667 | 0.124060955 | 0.117739074 |
| 137 | 0.179709499 | 0.138325183 | 0.132528703 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/tabular.py#L1009-L1043) · `tabular.py` · `sensor-outage` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L41)
- [Case prompt](../../../oss/data/cases.jsonl#L41) · [Answer key](../../../oss/data/answers.jsonl#L41)

---

[← oss-q040](oss-q040.md) · [All cases](../../README.md) · [oss-q042 →](oss-q042.md)
