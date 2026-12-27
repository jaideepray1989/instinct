# How can a small detector find tiny vehicles and people in drone photos?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · Original archive · `q50-drone-small-objects`

## Problem

Detect vehicles and people in high-resolution drone photos, where many objects are only a few pixels wide. A small YOLO detector, trained and run on the whole image at 2048 pixels, reaches 33.5 AP on the test set at 128 GFLOPs per image. Up to about four times the compute per image is acceptable.

**Objective** · Raise AP on the test set.

### Constraints

- Same small detector.
- Same training images.

## Measured results

Merging tile and full-image predictions before extracting boxes gained 1.8 AP points over one 2048-pixel pass after refinement on this dataset. The original method gained 1.05 points.

- **Metric** · AP on test-dev
- **Comparison** · Head-to-head comparison
- **Effect** · AP points over one pass at 2048 pixels

| ID | Intervention | Effect |
|---|---|---:|
| A | Tiles merged as boxes | -0.23 |
| B | **Tiles merged before boxes are formed** · Winner | **+1.8** |
| C | Higher input resolution | +0.5 |

**Limits** · The refined version was fixed after its authors had seen this dataset and was then confirmed on a second one; the version specified in advance gives +1.05.

## Interventions

### A. Tiles merged as boxes

Standard sliced inference (SAHI): detect on overlapping tiles and merge the boxes with non-maximum suppression or box fusion.

### B. Tiles merged before boxes are formed

Run overlapping tiles plus the full image and combine the raw dense predictions of all passes, weighted by position or coverage, before extracting objects.

### C. Higher input resolution

Train and run a single pass at a higher resolution, for example 2560 pixels.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **B** · Merging finished boxes from tiles.

</details>

<details>
<summary>Evidence excerpts from the archive</summary>

- `single pass 2048 38.47 33.48 128 9.6`
- `single pass 2560 39.51 33.98 203 13.6`
- `2048 + tiles, box fusion 38.85 33.25 562 50.8`
- `2048 + tiles, SCAHI 39.34 34.53 562 77.3`
- `2048 + tiles, SCAHI refined† 40.72 35.28 562 77.3`

</details>

## Sources

- [When Does Sliced Inference Pay Off? Resolution, Tiling and Dense Fusion for Small Object Detection](https://arxiv.org/abs/2611.12657) · 2026-11-09
  - Table 2, YOLOv10s on VisDrone
- [Case prompt](../../../archive/original/data/cases.jsonl#L50) · [Answer key](../../../archive/original/data/answers.jsonl#L50)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q49-solar-filaments](q49-solar-filaments.md) · [All cases](../../README.md) · [oss-q051 →](oss-q051.md)
