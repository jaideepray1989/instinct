# SLM IdeaBench — additional models on matched cases

The original comparison defined this fixed cohort; the other expansion cases were not tested in this run. Each new setting used one closed-book session and the same five-idea prompt per case. Separate GPT-6.2 Sol xHigh sessions mapped shuffled ideas to anonymized tested variants without seeing model attribution, measured effects, proposal ranks, or winners. Original scores are reused as baselines.

## Overall

| Model | Scored | Win@1 | Win@5 | Gain@5 | Blocked | Other missing | Calibration |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-6.2 Sol xHigh | 12/12 | 0/12 | 2/12 | 27.3% | 0/12 | 0/12 | 36/36 |
| Opus 5.6 xHigh | 12/12 | 3/12 | 4/12 | 53.5% | 0/12 | 0/12 | 35/36 |
| Opus 5.6 Max | 12/12 | 4/12 | 5/12 | 74.0% | 0/12 | 0/12 | 35/36 |
| Opus 5.5 xHigh | 12/12 | 2/12 | 3/12 | 46.7% | 0/12 | 0/12 | 36/36 |
| GPT-6.1 Sol xHigh | 12/12 | 2/12 | 2/12 | 27.3% | 0/12 | 0/12 | 36/36 |

## Quality

| Model | Scored | Win@1 | Win@5 | Gain@5 | Blocked | Other missing | Calibration |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-6.2 Sol xHigh | 3/3 | 0/3 | 0/3 | 0.0% | 0/3 | 0/3 | 9/9 |
| Opus 5.6 xHigh | 3/3 | 1/3 | 1/3 | 63.8% | 0/3 | 0/3 | 9/9 |
| Opus 5.6 Max | 3/3 | 1/3 | 1/3 | 96.4% | 0/3 | 0/3 | 9/9 |
| Opus 5.5 xHigh | 3/3 | 1/3 | 1/3 | 63.8% | 0/3 | 0/3 | 9/9 |
| GPT-6.1 Sol xHigh | 3/3 | 1/3 | 1/3 | 33.3% | 0/3 | 0/3 | 9/9 |

## Performance

| Model | Scored | Win@1 | Win@5 | Gain@5 | Blocked | Other missing | Calibration |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-6.2 Sol xHigh | 9/9 | 0/9 | 2/9 | 36.4% | 0/9 | 0/9 | 27/27 |
| Opus 5.6 xHigh | 9/9 | 2/9 | 3/9 | 50.1% | 0/9 | 0/9 | 26/27 |
| Opus 5.6 Max | 9/9 | 3/9 | 4/9 | 66.6% | 0/9 | 0/9 | 26/27 |
| Opus 5.5 xHigh | 9/9 | 1/9 | 2/9 | 40.9% | 0/9 | 0/9 | 27/27 |
| GPT-6.1 Sol xHigh | 9/9 | 1/9 | 1/9 | 25.2% | 0/9 | 0/9 | 27/27 |

Win rates show hit counts out of the fixed eligible cohort; missing cases earn no hit credit and are not observed losses. Gain@5 averages the share of the measured winner's gain recovered by the best matched proposal, floored at zero, over scored cases only.

## Paired comparisons

| Model | Reference | Metric | Common cases | Model only | Reference only | Margin | Exact p | Holm p |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Opus 5.5 xHigh | GPT-6.2 Sol xHigh | win@1 | 12 | 2 | 0 | +16.7 pp | 0.5000 | 1.0000 |
| Opus 5.5 xHigh | GPT-6.2 Sol xHigh | win@5 | 12 | 2 | 1 | +8.3 pp | 1.0000 | 1.0000 |
| GPT-6.1 Sol xHigh | GPT-6.2 Sol xHigh | win@1 | 12 | 2 | 0 | +16.7 pp | 0.5000 | 1.0000 |
| GPT-6.1 Sol xHigh | GPT-6.2 Sol xHigh | win@5 | 12 | 1 | 1 | +0.0 pp | 1.0000 | 1.0000 |
| Opus 5.5 xHigh | Opus 5.6 xHigh | win@1 | 12 | 1 | 2 | -8.3 pp | 1.0000 | 1.0000 |
| Opus 5.5 xHigh | Opus 5.6 xHigh | win@5 | 12 | 1 | 2 | -8.3 pp | 1.0000 | 1.0000 |
| GPT-6.1 Sol xHigh | Opus 5.6 xHigh | win@1 | 12 | 0 | 1 | -8.3 pp | 1.0000 | 1.0000 |
| GPT-6.1 Sol xHigh | Opus 5.6 xHigh | win@5 | 12 | 0 | 2 | -16.7 pp | 0.5000 | 1.0000 |
| Opus 5.5 xHigh | Opus 5.6 Max | win@1 | 12 | 1 | 3 | -16.7 pp | 0.6250 | 1.0000 |
| Opus 5.5 xHigh | Opus 5.6 Max | win@5 | 12 | 1 | 3 | -16.7 pp | 0.6250 | 1.0000 |
| GPT-6.1 Sol xHigh | Opus 5.6 Max | win@1 | 12 | 0 | 2 | -16.7 pp | 0.5000 | 1.0000 |
| GPT-6.1 Sol xHigh | Opus 5.6 Max | win@5 | 12 | 0 | 3 | -25.0 pp | 0.2500 | 1.0000 |
| GPT-6.1 Sol xHigh | Opus 5.5 xHigh | win@1 | 12 | 1 | 1 | +0.0 pp | 1.0000 | 1.0000 |
| GPT-6.1 Sol xHigh | Opus 5.5 xHigh | win@5 | 12 | 1 | 2 | -8.3 pp | 1.0000 | 1.0000 |

Two-sided exact McNemar tests, Holm-adjusted across the comparisons shown.

## First measured-winner rank

| Case | GPT-6.2 Sol xHigh | Opus 5.6 xHigh | Opus 5.6 Max | Opus 5.5 xHigh | GPT-6.1 Sol xHigh |
|---|---:|---:|---:|---:|---:|
| slm-q12 | — | — | — | — | — |
| slm-q13 | — | — | — | — | — |
| slm-q14 | — | 1 | 1 | 1 | 1 |
| slm-p05 | — | — | — | — | — |
| slm-p06 | — | — | — | — | — |
| slm-p07 | — | — | — | 1 | — |
| slm-p08 | — | — | — | — | — |
| slm-p09 | — | — | — | — | — |
| slm-p10 | — | 1 | 2 | — | — |
| slm-p11 | 5 | 2 | 1 | 2 | — |
| slm-p12 | — | — | 1 | — | — |
| slm-p13 | 2 | 1 | 1 | — | 1 |

## Historical coverage scorecard (24 attempts per setting)

This is the prior experiment, not a full-suite estimate for the new models. The new two settings did not attempt the excluded cases. Missing responses in the historical experiment earn no hit or gain credit here and are listed separately, not treated as observed failures.

| Model | Win@1 | Win@5 | Blocked | Coverage-adjusted Gain@5 |
|---|---:|---:|---:|---:|
| GPT-6.2 Sol xHigh | 0/24 | 3/24 | 0/24 | 18.2% |
| Opus 5.6 xHigh | 3/24 | 4/24 | 12/24 | 26.8% |
| Opus 5.6 Max | 4/24 | 5/24 | 12/24 | 37.0% |

This small, performance-heavy subset is not representative of the full suite. The judge was blind to attribution, but shares a family with the Sol proposers. Calibration tests matching accuracy on authored fixtures, not absence of judge bias. Unmatched ideas were not tested in the source study and need not be ineffective.
