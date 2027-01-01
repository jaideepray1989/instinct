# Heuristic Learning

Does a researcher use an earlier result to choose a better architecture on a new population? Each stream contains eight measured source problems and four hidden targets. The **56 targets** cover two mechanisms in each of seven model families. Each target supports all four decisions below. The pilot has a separate scorecard from the original 240 tasks.

[Reference cases](CASES.md) · [Protocol](PROTOCOL.md) · [Astra Max study](results/README.md) · [How to run a blind evaluation](../../docs/evaluation.md)

| Decision | What the agent does | What to check |
|---|---|---|
| Conditional transfer | Forecast which of two architectures will win before any edit. | Correct direction, calibration and success on both sides of a reversal |
| Learning from failure | Decide whether to retry a change that failed on the first source population. | Repeating a harmful edit and missing a useful retry |
| Experiment allocation | Choose one edit and then a second edit or a repeat. Lock the starter or a measured design. | Regret from missing the best design, regret from passing it over and slots to a practical hit |
| Final selection | Choose from identical noisy validation evidence for all eight designs. | Regret, practical hits and harmful overrides of the measured leader |

## Replay in a checkout

Use Python 3.12 or newer from the repository root. The saved scorecards require only the standard library. These commands do not train models or contact any provider.

```bash
python -m benchmark.heuristics list
python -m benchmark.heuristics validate
python -m benchmark.heuristics replay
python -m benchmark.heuristics astra
python -m benchmark.heuristics pages
```

Use `python -m benchmark.heuristics astra --csv targets.csv` for a 56-row table with both conditions, ceiling flags and paired changes on both panels. The CLI warns when a decision reaches 90%. The experienced pilot crossed this threshold for single retry decisions. The [study](results/README.md) also reports how often the researcher got both directions of a reversal right.

Pass `--out new-file.json` to either replay command to inspect each decision, matched gains and stream bootstrap intervals. Three scripted draws cover the following controls. The uniform policy samples two distinct edits and selects among the observed options, then uses a random arm for the independent selection test. The association policy combines training correlations and follows the validation leader. The neighbor policy shrinks that initial estimate toward similar earlier populations. On selection it blends 80% of scaled validation evidence with 20% of its prior. The shuffled control breaks the association between earlier features and outcomes within the visible history. Source counts of 0, 2, 4 and 8 give a learning curve.

## Can a researcher replace raw history with rules?

The [experimental memory study](experience/README.md) tests three conditional rules per mechanism, plan-aware reflection, and ranking the second probe. [Compare the five conditions](experience/RESULTS.md) or run `python -m benchmark.heuristics.experience`. The original raw-history results remain frozen.

## Where the researcher lost a good idea

With experience, Astra Max had a near-best option available after two probes in **139 of 168** decisions. It kept one in **113**. Of the 55 misses, 29 came from failing to find a competitive design and 26 came from passing one over. Cold researchers missed 47 during search and 27 at the final choice. A useful next experiment is to compare policies for spending the second probe on a repeat when a noisy score contradicts the source evidence.

On [the changing-session GR case](cases/gr/event-0544d176.md), all three experienced researchers first tried `010`, which averages the last four events in place of the first four. Its short validation score was 0.60885 NDCG@10 against 0.68399 for the starter. All three spent their second probe on another design and kept the starter. The private refits put `010` first on both workloads, at 0.69625 and 0.69714 against 0.68967 and 0.68930. With the separate eight-design shortlist, all three chose `010`.

## How the cases were constructed

These are original **controlled simulations**. No external dataset, opaque language-model grader or table of assigned winners is required. The same mechanism recurs under different mixtures of six response drivers. New observations, independent cohort parameters and distinct random streams separate prior and target populations. The pilot tests transfer within a mechanism. Source and target share the implementation of that mechanism. It does not test generalization to an unseen codebase or production corpus.

| Family | Mechanisms | Target metric |
|---|---|---|
| DNN | Slate calibration and query matching | RMSE |
| GR | Event gating and category routing | NDCG@10 |
| SLM | Address alignment and delimiter scope | Log loss |
| Sets | Cardinality and point cloud geometry | RMSE |
| Tabular | Missing measurements and heavy tails | RMSE |
| Temporal | Differencing and seasonal pooling | RMSE |
| Vision | Fine residuals and spatial pooling | RMSE |

The [encoders](encoders.py) compute three switchable feature paths. The 8 combinations are independently trained neural predictors. Their feature bottlenecks, skip paths and aggregation choices vary while the decoder, data and training budget are paired. GR predicts one item in a catalog of 16. SLM predicts the next symbol in a 16-token vocabulary. These small models let a CPU evaluator measure every option, including those the researcher never chose.

We screened 128 candidate populations per stream with six paired fits on the final simulator design. We used additional development refits to check shortlisted populations, favoring both directions for each question, different winners and practically separated choices. The [cohort registry](cohorts.json) freezes the selected 112 sources, 56 targets and paired changes. Calibration and replication use new draws. The balance is intentional and cannot estimate the prevalence of favorable edits in the wild.

The [release checks](validation.py) cover source separation, empirical failures, both directions within each stream, at least three distinct winners per stream on each pack, no more than two near-best choices per target per pack, and a spread above six practical margins. Every release comparison must resolve on both packs. Fresh studies retain all cases, including inconclusive ones.

## Refit on CPU

Install the [same ML environment](../autoresearch/requirements.txt) used for the architecture experiments. Use a fresh output directory outside the checkout.

```bash
python -m pip install -r benchmark/autoresearch/requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
python -m benchmark.heuristics build "$work/check" --workers 4 --reference
python -m benchmark.heuristics build "$work/fresh" --workers 4
python -m benchmark.heuristics validate --panel "$work/fresh/panel.json"
```

The first build compares all fits with the saved CPU data. This exact check is sensitive to library and CPU differences. Reference training used Python 3.12.14 and PyTorch 2.7.1+cpu on Linux x86-64. The second build generates fresh private examples and refit initializations. Its output includes evaluator-only data. New draws retain the same fixed problem definitions and public measurements.

## Example researcher integration

Use the [JSON session walkthrough](PROTOCOL.md) when the agent is untrusted. For a trusted offline example, this code runs the public-packet baseline and verifies its lock.

```python
from benchmark.heuristics import baselines, scoring, session

panel = session.load(session.REFERENCE)
record = baselines.run(panel, policy="neighbors", count=8, draw=0)
rows = scoring.score(panel, record)
print(scoring.summarize([rows])["regret"])
```

The caller can use a researcher with its own recall and reflection policy. Expose only the permitted source prefix. Keep retrieval, model calls and hypotheses inside the agent. The benchmark accepts observations and structured actions, and does not modify the core memory APIs.

## Maintenance

Run `python -m unittest discover -s tests -p 'test_heuristics.py' -v`. Regenerate only the case pages with `python -m benchmark.heuristics pages --write` and the saved study tables with `python -m benchmark.heuristics astra --write`. A change to the task or scoring design needs a new calibration. Do not silently rescore a historical result under changed assumptions.
