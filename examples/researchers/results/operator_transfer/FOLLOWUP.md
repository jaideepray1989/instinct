# Keeping independent designs when memory is available

**The fallback recovered 3.58 points in replay and still trailed matched Max by 4.12.** The largest remaining loss was Four Hour Storage. The independent design used the running sum of hourly energy imbalances. A generic cross matrix was eligible on all three draws, so the fallback never asked the independent author for that design.

This page separates a reconstruction using archived panel scores from a development exercise on public validation data. The [prespecified study](README.md) and its original significance test are unchanged. There is no new independent test of superiority here.

## Replay of the opening fallback

| Supplemental tasks | Matched Max | Original memory | Fallback | Change vs Max | Change vs memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| All 14 | 43.854 | 36.156 | 39.736 | −4.118 | +3.580 |
| 7 DNN | 40.697 | 26.935 | 32.810 | −7.887 | +5.875 |
| 7 GR | 47.012 | 45.378 | 46.662 | −0.349 | +1.284 |

The [fallback](../../evidence_blocks/fallback.py) uses the independent author when no grounded proposal survives. It followed the independent arm on 24 openings and the original memory arm on 18. We replayed the actual [researcher](../../evidence_blocks/) using archived decisions and two-seed fits, checking every program, hypothesis, timeout, final lock and commitment. All 42 complete trajectories matched. Three timed-out edits consumed their slots. After fixing all routes we checked the 84 corresponding panel receipts.

The screening request used the original case payload and verdict with different batch instructions. Names and source structure in prior attempts can reveal origin even when option labels omit it. This analysis cannot predict how a new reviewer would respond. The fallback was designed after inspecting the original scores. All results reuse measurements from the two original arms. No scores entered the routing rule, and there was no new significance test.

- Against Max, the fallback won on two tasks, tied on six and lost on six. Against original memory it won on five, tied on eight and lost on one. Each task averages three paired draws.
- Of 34 independent challenger edits, ten won validation. Of nine memory edits, none won. The other winners were routine drafts or the incumbent.
- Crew Audition recovered 35.208 points relative to memory. The fallback used the independent design twice. It still lost 18.858 points on average to Max.
- Four Hour Storage lost 35.706 points to Max. Together with Crew Audition those two tasks explain 54.564 of the 57.656 summed task-point deficit. This is a diagnosis on observed outcomes.

[Per-task and per-draw scores](fallback.csv) · [42 routing decisions and commitments](routes.csv) · [Verification code](replay_fallback.py)

## Selective rescue on public validation

The [new option](../../../../docs/ranked-memory.md#save-memory-for-the-final-experiment) gives the independent researcher priority. After four experiments, check whether any eligible independent challenger remains distinct from the drafts and prior experiments. If the researcher has exhausted those options, ask memory about the two new plans, the latest validation leader and the last pair of results. Adapt one reviewed mechanism, filter its actual implementation for relevance, then compare the survivors against the backup. Only experiment six can change. The model with the highest validation score wins under the original tie rule.

| Family | Runs | Memory calls¹ | Replacements | New winners | Max NDCG@10 | Rescue NDCG@10 | Difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DNN | 21 | 8 | 8 | 4 | 0.957291 | 0.957386 | +0.000094 |
| GR | 21 | 8 | 2 | 0 | 0.926453 | 0.926453 | 0 |
| All | 42 | 16 | 10 | 4 | 0.941872 | 0.941919 | +0.000047 |

¹ Each intervention uses one recall and one reflection. The comparison averages validation NDCG@10 across all task-draw pairs, including unchanged runs. Deltas use unrounded values. These units differ from the original private Instinct points.

All 16 opportunities followed fourth-edit retirement. Two had no available implementation after reflection and four more abstained during adaptation. On the remaining ten, relevance review admitted the residual version and the final reviewer preferred it to the backup. All ten were eligible. The selection rule kept earlier experiments on six of these runs. The results below compare the new finalist with the original validation winner in the same draw.

| Task | Draw | Residual | Seed 1 Δ | Seed 2 Δ | Mean Δ |
| --- | ---: | --- | ---: | ---: | ---: |
| Fare Filter | 1 | Cross, alignment | +0.000599 | +0.001081 | +0.000840 |
| Proof Match | 2 | Cross, distance | +0.000256 | +0.000721 | +0.000488 |
| Fleet Load | 3 | Order bottleneck | −0.002102 | +0.002455 | +0.000176 |
| Studio Taste | 3 | Cross, alignment | +0.007960 | −0.007015 | +0.000472 |

**Only two gains held on both seeds.** All four mean gains fall below the benchmark's 0.005 NDCG practical threshold. Neither GR pointer beat its prior leader. The evidence suggests that keeping independent designs avoids some large losses. It gives little reason to expect a large benefit from the current rescue implementations.

### Scope and reproducibility

- All 42 independent paths used the original three draws per task and six slots. We reused the independent choices, including untriggered final votes, and verified the complete first five experiments against the saved histories. To compare the archived review packets, the replay restores old prior proposal labels for those votes. The live rescue agent uses the hypothesis in place of an explicit origin label.
- GPT-6.3 Astra at max reasoning made fresh rescue decisions only. Separate contexts per draw handled retrieval and reflection, adaptation, relevance and final ranking. The independent arm has fewer proposal and inference calls. Model weights, problems and some programs are shared. The ten replacements required nine distinct two-seed evaluations because Studio Taste used identical code and seeds in draws one and two. One pre-existing sixth-slot timeout remained. All six slots count regardless of eligibility.
- During verification before fitting, the staged pairs were converted from Python tuples to lists to match the saved JSON representation. All decision files were preserved. The archive contains the original script, one-line diff and before/after checksums.
- These are public development results. The investigator had already seen the cohort. Validation determined the final model, which biases the comparison. Repeating a training run or inspecting another seed would not make these 14 tasks independent. No new private panels, p-values or claims of generalization accompany this diagnostic.

[All 42 public validation comparisons](rescue.csv) · [Original experiment log](experiments.csv) · [Agent code](../../evidence_blocks/)

From the repository root, check both tables with the standard library.

```bash
python -m unittest discover -s tests -p test_operator_transfer.py
python -m examples.researchers.results.operator_transfer.fallback_results
```

The accompanying replay archive also contains the task registry, model decisions, new validation fits and a verification script. Use the repository's CPU environment and run `bash verify.sh` from the extracted directory.
