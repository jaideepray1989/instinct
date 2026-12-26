# SLM architecture pilot — GPT-6.2 Sol, extra high

One closed-book proposal response per case. A separate session of the same model
matched proposals to tested changes without seeing the outcomes. Calibration
checks label matching, not whether public source material was in the model's training data.

Calibration: 9/9 labels matched.

| Case | First idea | Rank of measured winner | Win@1 | Win@5 |
|---|---|---:|---:|---:|
| slm-q01 | Token-routed FFN sidecars | — | 0 | 0 |
| slm-q02 | Progressive depth growth | — | 0 | 0 |
| slm-p01 | Causal 16-token patches | — | 0 | 0 |

**Win@1: 0/3. Win@5: 0/3.**

These are descriptive smoke-test results, not a model comparison or an estimate of general performance.
