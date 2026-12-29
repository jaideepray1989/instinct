# Delaying ranked memory until the fourth Plateau rescue

**Delayed ranking confirmed 38 of 63 attempts. Plain Astra Max and the current combined-memory policy each confirmed 37.** The one-rescue lead was too small to establish a reliable improvement. The same SLM task accounts for the entire advantage over plain Max on both the original and fresh panels.

The comparison uses all 21 Plateau tasks and three independent researcher draws. We reused the plans, saved memory proposals and paired evaluation panels from the [previous comparison](../README.md). Three new Astra Max reviewers ranked the final alternatives. The primary comparison was run on previously evaluated cases. A second set of panels checks sensitivity to evaluation data and seeds while holding every decision fixed.

## What changed

| Policy | First two rescues | Last two rescues |
|---|---|---|
| A · Plain Max | Run both original drafts | Run both follow-up drafts |
| D · Current ranked memory | Hold the first draft fixed and rank replacements for the second at the stall | Use that pair's validation feedback to draft two more rescues |
| L · Delayed ranked memory | Run both original drafts | Use A's follow-up pair. Hold the third fixed and rank replacements for the fourth before either runs |

D and L use the same combined paper and Search experiment memory, with plan-aware recall, reflection and adaptation at the stall. L saves those two proposals. Its reviewer sees the six measured rows, the fixed third proposal and the remaining options in anonymous order. The reviewer receives no measurements for rescue three or four. Validation selects the best eligible trial across the four supplied trials and four rescues. The endpoint is Instinct's held-out `plateau.confirmed` against the original incumbent.

## Confirmed rescues

| Panel | Draw | Plain | Current | Delayed |
|---|---|---:|---:|---:|
| Original | 1 | 14/21 | 13/21 | 14/21 |
| Original | 2 | 12/21 | 13/21 | 12/21 |
| Original | 3 | 11/21 | 11/21 | 12/21 |
| **Original** | **All** | **37/63 (58.7%)** | **37/63 (58.7%)** | **38/63 (60.3%)** |
| Fresh | 1 | 14/21 | 13/21 | 14/21 |
| Fresh | 2 | 13/21 | 13/21 | 13/21 |
| Fresh | 3 | 13/21 | 13/21 | 14/21 |
| **Fresh** | **All** | **40/63 (63.5%)** | **39/63 (61.9%)** | **41/63 (65.1%)** |

### By architecture

The table gives original-panel successes. Net differences count rescues gained or lost. Only SLM had any binary outcome changes on either panel set.

| Family | Plain | Current | Delayed | Delayed vs current | Delayed vs plain | Fourth drafts replaced |
|---|---:|---:|---:|---:|---:|---:|
| DNN | 3/15 | 3/15 | 3/15 | 0 | 0 | 4 |
| GR | 12/15 | 12/15 | 12/15 | 0 | 0 | 2 |
| Sets | 6/9 | 6/9 | 6/9 | 0 | 0 | 1 |
| SLM | 12/15 | 12/15 | 13/15 | +1 | +1 | 7 |
| Tabular | 4/9 | 4/9 | 4/9 | 0 | 0 | 3 |

### Paired statistics

| Panel | Delayed vs | Wins / ties / losses across 63 attempts | Tasks up / tied / down | Difference in percentage points [95% CI] | Exact p | Holm p |
|---|---|---:|---:|---:|---:|---:|
| Original | Current | 2 / 60 / 1 | 1 / 19 / 1 | +1.59 [−4.76, +9.52] | 1.00 | 1.00 |
| Original | Plain | 1 / 62 / 0 | 1 / 20 / 0 | +1.59 [0.00, +4.76] | 1.00 | 1.00 |
| Fresh | Current | 2 / 61 / 0 | 1 / 20 / 0 | +3.17 [0.00, +9.52] | 1.00 | 1.00 |
| Fresh | Plain | 1 / 62 / 0 | 1 / 20 / 0 | +1.59 [0.00, +4.76] | 1.00 | 1.00 |

Each task contributes its sum of three paired binary differences to a two-sided exact sign-flip test. Holm correction covers the two comparisons within each panel set. The original set is primary. The 95% percentile intervals resample 21 tasks in pairs 50,000 times. With only one or two discordant tasks these intervals can end at zero and should be interpreted cautiously. Whole-source and whole-family sign flips also give p = 1.00 for both comparisons. No evidence of equivalence follows from these tests.

## What the ranker changed

Of 126 saved combined-memory proposals, 19 duplicated the fixed third draft and 20 duplicated the fourth draft. The 87 distinct challengers gave 57 decisions at least one alternative. Six had only the independent backup. The reviewer kept the plain fourth draft 46 times and replaced it 17 times. Four replacements changed the final selected model.

- **Two memory candidates won validation.** On `plateau.sets.clearing-price` in draw 1 and `plateau.gr.dislikes` in draw 3, both confirmed on the original panels. Plain Max also succeeded on both. The first case's RMSE improvement rose from 0.00638 to 0.01874. The second case's NDCG gain fell from 0.00681 to 0.00575.
- **Two replacements let earlier trials win.** On `plateau.slm.statement` in draw 1 the third rescue became the winner and both policies succeeded. On `plateau.slm.operator` in draw 3 the first rescue became the winner. This was the only added confirmation over plain Max.
- **Two SLM tasks explain the timing comparison.** Delayed beat current on `operator` in draws 1 and 3 and lost `statement` in draw 2. Only the two wins persisted on fresh panels.

### The decisive case

On `plateau.slm.operator`, the model predicts the next Python operator family from 16 normalized tokens. In draw 3, plain Max chose a GRU with the lowest validation NLL (1.09034). Its held-out NLL improvement of 0.00624 missed the required 0.01108.

The delayed reviewer substituted a dilated mixer with a linear head for the fourth rescue. This proposal scored 1.10594 on validation, so the first rescue, a dilated mixer with a residual head at 1.09167, stayed in front. It improved held-out NLL by 0.02632. On the fresh panel its improvement was 0.03744, compared with 0.00729 for the GRU. **The gain came from displacing a misleading validation winner.** The replacement itself never became the selected model.

## Scope and reproducibility

The original researcher draws used separate maximum-effort `gpt-6.3-astra` contexts. Each original follow-up researcher saw a batch of public histories from several arms in its draw. The new reviewers worked in three fresh contexts with the plain histories only. Filesystem access was instruction-scoped and explicit origin labels were hidden. The comparison covers the whole policy change, including which follow-up histories and competing drafts are available. This design does not isolate the effect of information alone. A separate unranked replacement control would be needed to establish whether ranking beat chance.

All 189 sessions used four rescue attempts and passed the lock checks. Each of the two evaluation sets used three refit seeds per task and draw shared across policies. The fresh data and refit seeds were disjoint by seed from the original set. These remain repeated evaluations of the same 21 task definitions. No newly evaluated results entered memory.

[Analysis plan](PLAN.md) · [Decisions and outcomes](paired.csv) · [Anonymous rankings with origins restored](review.csv) · [Rates](rates.csv) · [All tests](tests.csv) · [Reviewer prompt](review.txt) · [Implementation](../timing.py)

### Offline replay

Use the [parent environment instructions](../runbook.md) with Python 3.12 and the repository root on PYTHONPATH. From `examples/research_memory/paired`, run the following commands.

```bash
sha256sum --check --quiet delayed/protocol.sha256
python recordings.py restore
python timing_report.py
python -m unittest discover -v
```

The first Python command restores the earlier frozen controls. The report command verifies the blind review packets and the first seven trials of each delayed session, reconstructs the fourth attempt, checks the session digests and reapplies the benchmark confirmation rule to stored measurements. No API access or model training is needed for replay. The [live evaluation driver](../timing_run.py) requires evaluator-held panels and is separate from offline replay. Private examples and seeds are excluded.
