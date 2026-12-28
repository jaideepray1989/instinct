# Instinct benchmarks

[Run the CPU demo](../docs/quickstart.md) · [Evaluate an agent](../docs/evaluation.md) · [Compare policies](../LEADERBOARD.md)

## Four architecture research questions

The 240 trainable problems have six suite names. Search, Transfer and Plateau share a configuration grid. The remaining three suites each test a different research decision.

| Category | Tasks | Research decision |
|---|---:|---|
| Architecture search | 100 | Choose a configuration in [Search](autoresearch/search/README.md) (20), generalize in [Transfer](autoresearch/transfer/README.md) (50) or continue a stalled [Plateau](autoresearch/plateau/README.md) run (30). |
| [Diagnosis](autoresearch/diagnosis/README.md) | 50 | Commit to a cause before repairing an encoder. |
| [Hard Discovery](autoresearch/discovery/README.md) | 50 | Write an architecture that beats a strong incumbent on two evaluator workloads. |
| [Interactions](autoresearch/interactions/README.md) | 40 | Predict the joint effect of two changes and run a four-arm ablation. |

From an installed [CPU environment](../docs/quickstart.md#train-and-score-a-model), run `python -m scripts.verify_architectures`. It trains every starter on one validation seed, checks all public and private inputs, exports every participant packet, and scores one locked run from each suite. These checks exercise the evaluator and supply no estimate of a researcher's success rate.

[All task definitions](autoresearch/README.md) · [Scoring criteria](autoresearch/SCORING.md) · [Participant isolation](autoresearch/PROTOCOL.md)

## Additional evaluations

* [Harness Optimization](harness/README.md) measures how changing the researcher prompt and tool policy affects architecture selection across the same 240 tasks. Compare GEPA and Harness² with a fixed researcher and a fixed four-run control.
* [Research Proposals](proposals/README.md) evaluates written ideas against 178 historical cases, including 106 OSS experiments. Browse the [case index](proposals/cases/README.md) by quality, efficiency or architecture.
* [Literature memory](paper_memory/README.md) and [combined reflection](combined/README.md) compare research decisions with and without prior evidence. Their paired architecture results remain available for offline replay.
* The [policy comparisons](../results/README.md) distinguish trained model scores from historical proposal matches.

The two ranking tasks use generated inputs. No task requires bundled third-party issue text, search indexes or per-user recommendation histories.
