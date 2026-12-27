# How can an imager locate a bright spot against uneven illumination?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Computer vision](README.md) · OSS experiments · `oss-q068`

## Problem

An imager must locate a single compact source against a tilted background. Its peak intensity is one above the local background and its Gaussian width is two pixels. The brightest raw pixel sometimes lands on the bright side of the field.

**Objective** · Minimize the average Euclidean distance to the true subpixel source center.

### Constraints

- Return a single integer pixel location without fitting to neighboring frames.
- Use no supplied background slope or center coordinates.

## Measured results

With **Local background rejection**, mean localization error (pixels) fell from 19.545 to 0.51143. This intervention ranked first or tied for first in 3 of 3 paired observations.

**Metric** · localization error (pixels) (lower is better). Positive effects indicate improvement.

| ID | Intervention | Mean | Effect |
|---|---|---:|---:|
| — | Argmax of raw intensities | 19.54451122 | — |
| A | Single-scale smoothing | 22.236192005 | -2.691680785 |
| B | **Local background rejection** · Winner | 0.511433731 | **+19.033077489** |

**Limits** · There is exactly one target, well away from the border. Tilted backgrounds need not model real clutter.

## Interventions

### A. Single-scale smoothing

Pick the peak after a Gaussian blur of width 1.5 pixels.

### B. Local background rejection

Maximize a difference of Gaussians, sigma 1.5 minus sigma 4.

<details>
<summary>How the benchmark distinguishes similar proposals</summary>

These examples do not qualify for the corresponding intervention.

- **A** · Exclude any explicit correction for background variation.
- **B** · Exclude subtracting a global constant or using a single smoothed map.

</details>

## Paired observations

Independent simulations with NumPy default_rng seeds 17, 53 and 101. Average over 48 independently drawn 48 by 48 fields per seed. Source center uniform on [7,41] in both axes. Uniform planar slopes from -0.03 to 0.03 per pixel with independent Gaussian noise of SD 0.30.

| Seed | Baseline | A | B |
|---|---:|---:|---:|
| 17 | 18.228209589 | 22.153112534 | 0.521609433 |
| 53 | 19.828826459 | 23.637087227 | 0.540902707 |
| 101 | 20.576497612 | 20.918376254 | 0.471789053 |

## Sources

- [Experiment code](https://github.com/jaideepray1989/instinct/blob/0ec1de9353caafc22e0b959652994b767ff682b7/benchmark/idea_bench/oss/experiments/vision.py#L1087-L1121) · `vision.py` · `localize` · 2026-12-26
- [Full-precision measurements and protocol](../../../oss/data/measurements.jsonl#L68)
- [Case prompt](../../../oss/data/cases.jsonl#L68) · [Answer key](../../../oss/data/answers.jsonl#L68)

---

[← oss-q067](oss-q067.md) · [All cases](../../README.md) · [oss-q069 →](oss-q069.md)
