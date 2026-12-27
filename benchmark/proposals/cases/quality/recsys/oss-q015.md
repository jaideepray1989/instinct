# Which browsing patterns help predict the next click in a session?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Recommender systems](README.md) · OSS experiments · `oss-q015`

## Problem

A next-click suggestion list uses global frequencies of page destinations. Sessions navigate a catalog of 120 pages with repeated paths and occasional jumps.

**Objective** · Maximize NDCG@10 for the sixth click given the fifth click in each session.

### Constraints

- Use only the first five clicks of each session to collect counts.
- At prediction use at most the current page. Revisits are allowed.

## Measured results

With **Forward links**, mean NDCG@10 rose from 0.070059 to 0.52918. This intervention ranked first or tied for first in 5 of 5 paired observations.

**Metric** · NDCG@10 (higher is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Global training destination counts | 0.070059158 | — |
| A | **Forward links** · Winner | 0.529175486 | **+0.459116328** |
| B | Undirected links | 0.426012335 | +0.355953177 |

**Limits** · The walk has no intent state beyond the current page. This is a continuation task with shared sessions.

## Interventions

### A. Forward links

Rank by observed one-step destination counts from the current page.

### B. Undirected links

Add outgoing and incoming counts of adjacent page pairs.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Combine inbound and outbound counts or skip intermediate pages.
- **B** · Keep only one direction or use session-level co-occurrence.

</details>

## Paired observations

Synthetic simulation with paired NumPy seeds (38, 430, 1957, 2004, 6619). 1,500 six-click sessions. Each step chooses one of four fixed successors or resets with probability 0.2. Predict the held-out sixth click. All alternatives see the same draw. Rank ties use ascending candidate index.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 38 | 0.064491723 | 0.529831662 | 0.42468826 |
| 430 | 0.071570095 | 0.537339562 | 0.432558529 |
| 1957 | 0.075984896 | 0.530405521 | 0.428691377 |
| 2004 | 0.063033409 | 0.524836991 | 0.417836253 |
| 6619 | 0.075215669 | 0.523463696 | 0.426287257 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/ranking.py#L923-L954) · `ranking.py` · `flow` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L15)
- [Case prompt](../../../oss/data/cases.jsonl#L15) · [Answer key](../../../oss/data/answers.jsonl#L15)

---

[← oss-q014](oss-q014.md) · [All cases](../../README.md) · [oss-q016 →](oss-q016.md)
