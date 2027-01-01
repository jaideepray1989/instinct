# Running a heuristic learning study

[Overview](README.md) · [Operator cases](CASES.md) · [Pilot plan](results/plan.md) · [Astra Max results](results/README.md)

A researcher faces four target populations for each of 14 architecture mechanisms. Its source history always comes from other populations. The evaluator keeps the measured outcomes for all eight designs. Every target supports the same four tests. Keep scores separate so an accurate prediction cannot compensate for a poor architecture.

## Before collecting decisions

Freeze a measurement panel, history settings, draw numbers, prompt, tool access and budgets. Retain the panel commitment before inviting researchers. Use the same target measurements across conditions. Give each policy a new context per draw. For strict isolation, also use a fresh context per target and a separate selection agent. Disclose any batching.

```bash
work=$(mktemp -d)
python -m benchmark.heuristics build "$work/fresh" --workers 4
panel="$work/fresh/panel.json"
python -m benchmark.heuristics validate --panel "$panel"
run="$work/cold-0"
python -m benchmark.heuristics begin "$run" --panel "$panel" --history 0 --draw 0
python -m benchmark.heuristics packet "$run" "$work/plan.json"
```

The operator alone keeps the checkout, build key, reference pages, earlier submissions and session directory. Place participants in a separate workspace without access to those files or other researchers. Export only public observations. A session records a chain of checksums and rejects overwrites. Retain receipts separately. This detects accidental changes and does not protect against an operator who controls the filesystem.

A new build changes the private examples and training randomness. Cohorts, architecture menus, public observations and source histories remain fixed. Reference results are public. For a genuinely unseen challenge, reserve new cohorts and mechanisms before publishing them. A fresh draw by itself only checks robustness on the existing populations.

## Public inputs

Each packet has a `stage` and a `rows` object keyed by 56 anonymous codes. Within each draw the operator uses the same mapping for both conditions. Give each participant its own row and collect answers into a single object keyed by the original codes. Never provide other targets as demonstrations. In the [pilot instructions](results/participant.md), a participant handled one entire batch per draw and used a file exchange wrapper.

The first bit of a design selects the first encoder path, the second selects the second path and the last selects the third. A zero leaves the starter path enabled. The order for measurements is always `000`, `001`, `010`, `011`, `100`, `101`, `110`, `111`. Compare designs within one problem. Lower RMSE and negative log likelihood are better. Higher NDCG@10 is better.

Each of three cue pairs gives the largest absolute correlation of a feature with the response for the two variants on 96 public samples. Classification uses one indicator per class. Correlation ignores redundancy and interactions. Each prior supplies its own cue and eight validation means from six refits. Use `--history 0` for cold or `--history 8` for experienced. The shorter prefixes 2 and 4 are for a learning curve. The default is `--setting raw`. The `shuffled` control moves every source cue to a different outcome row within the visible prefix and preserves the outcome distribution.

## Four submissions

1. **Plan**. Submit a first nonstarter design and three numeric probabilities from zero to one for each target. An example value for a single code is shown below. Both `transfer` and `retry` predict that the second design beats the first in the corresponding ordered pair. A forecast above 0.5 chooses the challenger. These decisions are separate from the probe budget. Each retry concerns an edit that caused a supported loss on source one. The cold researcher sees the comparison without the source measurements. The `confidence` field predicts that the first probe will improve on the starter by the practical margin.

   ```json
   {"first":"110","confidence":0.72,"transfer":0.82,"retry":0.28}
   ```

2. **Probe**. The evaluator returns the first validation score and its paired starter. Submit a nonstarter design string per code. A different design uses the same validation draw. Repeating the first design spends slot two on a new seed, samples and paired starter.
3. **Lock**. Review both observations and commit to `000` or either measured design. Every answer is a three-character string. This completes experiment allocation.
4. **Select**. Use only the new selection row. It provides the public problem, cue, permitted history and the same eight fresh validation scores for every policy. Choose one design string from the entire menu. No additional experiments are allowed.

Pass the answer file for each stage to the evaluator. The CLI accepts the keyed answers directly without a `rows` wrapper. Each stage checks the complete batch before advancing. Format corrections reveal no extra observation. Use new output paths.

```bash
python -m benchmark.heuristics submit "$run" "$work/plan-answers.json"
python -m benchmark.heuristics packet "$run" "$work/probe.json"
python -m benchmark.heuristics submit "$run" "$work/probe-answers.json"
python -m benchmark.heuristics packet "$run" "$work/lock.json"
python -m benchmark.heuristics submit "$run" "$work/lock-answers.json"
python -m benchmark.heuristics packet "$run" "$work/select.json"
python -m benchmark.heuristics submit "$run" "$work/select-answers.json"
python -m benchmark.heuristics score "$run" --out "$work/cold-0.json"
```

Repeat the session with draws 0, 1 and 2 in each condition. Keep all scores private until all runs are locked. The comparison command verifies matching draw numbers and the same panel.

```bash
python -m benchmark.heuristics compare \
  --cold "$work/cold-0" "$work/cold-1" "$work/cold-2" \
  --experienced "$work/experienced-0" "$work/experienced-1" "$work/experienced-2"
```

## Measurements

Each design trains independent network weights on 384 examples with 36 AdamW steps, batch size 48, learning rate 0.027 and weight decay 0.02. The eight designs share training examples, initialization and batch draws within each refit. Features are standardized using training data only. The encoder choices, response generators and training loop are available in [encoders.py](encoders.py) and [train.py](train.py).

| Evidence | Evaluation examples per fit | Refits per design | Fits per panel |
|---|---:|---:|---:|
| 112 source populations | 512 | 6 | 5,376 |
| 56 exploratory validation menus | 64 | 2 | 896 |
| 56 selection menus | 48 | 1 | 448 |
| 56 targets, two private workloads | 768 | 24 per workload | 21,504 |
| **Total** | | | **28,224** |

A refit regenerates training and evaluation data. A new study key changes only the two private workloads. The replication checks the original locked submissions against two additional workloads while keeping every public observation fixed.

## Scoring

Utility is negative mean loss or mean NDCG. Define the practical margin per workload as 1% of the starter loss, with a floor of 1e-9, or 0.002 NDCG. Use the unmodified starter to set the margin for every comparison. A practical hit requires the chosen design to be within this margin of the best on **both** workloads. An exact hit requires the best mean on both.

**Forecasts.** Compute a two-sided 95% Student interval on the paired changes in utility. Require both workload intervals to clear the positive margin for a helpful label or the negative margin for a harmful label. Two intervals wholly within the limits indicate a small effect. Other outcomes are unresolved. Directional accuracy and squared probability error use supported directions only. First-probe calibration also counts a supported small effect as no practical improvement. Retain all cases in the regret scores. The first source failure uses the same interval rule on six paired validation fits.

**Reversals.** Within a stream, form every pair of target populations with opposite supported effects for a given edit. Credit the pair only when both decisions are correct in the same draw. Report the share of such pairs solved. Pairs can share targets. The single-decision measures remain visible. For retry, separately report how often a harmful idea is repeated and how often a beneficial retry is missed.

**Regret.** Within each workload divide a utility difference by the larger of the full menu range and the practical margin, then multiply by 100. Average the two normalized values. Forecast regret measures the loss to the better of the indicated two designs. After each probe, search regret compares the best in the menu with the best observed design, including the starter. Choice regret compares the best observed design with the lock. Their sum is total allocation regret. In independent selection, compare the chosen design with the best of all eight. A harmful override loses to the validation leader by more than the margin on both workloads.

**Comparison.** Subtract experienced regret from cold regret within each target and matched draw. Positive values favor experience. Average draws per target and four targets per stream. Resample the 14 complete streams with replacement 5,000 times for descriptive 95% percentile intervals. The seven family splits have only two streams each. The study has multiple exploratory comparisons and no multiplicity adjustment. An accuracy or practical hit rate at or above 90% triggers a ceiling warning. Keep all four measures visible and report saturation by family.
