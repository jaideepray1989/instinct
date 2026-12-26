# IdeaBench — SLM architecture expansion and effort comparison

This is a standalone SLM slice of WinningIdeaBench. It extends the three-case pilot with additional small language model **quality** and **performance** decisions, using the same proposal-and-match protocol. This edition preserves the original pilot and the full Sol evaluation and adds the available results from the two 5.6 effort settings.

The **matched-model extension** compares two more settings on the fixed set of 12 cases scored by both 5.6 settings. The other 12 expansion cases were not attempted by the two new settings. The historical full-suite scorecard remains separate from the matched comparison.

The expansion adds **24 cases: 12 quality and 12 performance**, for **27 total**. Quality covers normalization, vocabulary heads, attention and recurrent state, sparse routing, long-context retrieval, and compact task read-outs. Performance covers measured pretraining and rollout throughput, phone and edge inference, speculation, GPU prefill and KV-cache management, quantization, and structural pruning.

The recorded pilot uses **GPT-6.2 Sol at extra-high (`xhigh`) effort only**. Each proposal session gets one case, with no paper title, answer key, tested alternatives, or measured effects. In the recorded pilot, a fresh session of the same model matched shuffled proposals to anonymized tested alternatives, without seeing effects, winning labels, or the proposal order. The scorer uses the published measurements, not the judge's opinion of an idea.

| What | Where |
|---|---|
| Closed-book situations, objectives and constraints | `data/cases.jsonl` |
| Private-to-the-proposer measured answer key and source citations | `data/answers.jsonl` |
| Label-matching checks | `data/judge_gold.jsonl` |
| Release counts and explicit record of which cases have scores | `data/release.json` |
| All cases with study dates, measurements and limitations | `case-catalog.md` |
| Original pilot source notes | `case-notes.md` |
| Recorded model proposals and matching output | `results/replies.jsonl`, `results/judge-sol-xhigh.json` |
| Replayable judged rows and descriptive score | `results/judged.jsonl`, `results/pilot.md` |
| Expansion scores by track, date and case | `results/expansion/report.md` |
| Expansion proposals, raw blind labels, final rows, and fixture checks | `results/expansion/` |
| Paired comparison, coverage, raw data, and case-level winner ranks | `results/comparison/` |
| Per-setting case coverage and configuration | `results/comparison/run-manifest.json` |
| Additional matched models, historical coverage scorecard, and per-case results | `results/matched-models/report.md` |
| Additional raw proposals, blinded labels, scored rows, and per-case status | `results/matched-models/` |

## Verify and replay

Use Python 3. No network or model credentials are needed to validate or replay the recorded run.

```sh
python3 -m winidea validate
python3 -m unittest discover -s tests
python3 -m winidea.slm_pilot
python3 -m winidea.slm_expansion_eval replay
python3 -m winidea.slm_compare replay --partial
python3 -m winidea.slm_matched replay
```

`python3 -m winidea.slm_pilot --blind-input` reconstructs the anonymized matching input. `python3 -m winidea.slm_pilot --judged-out replayed.jsonl` also saves IdeaBench-format scored rows.

The expansion replay reconstructs each fixed shuffle and checks that the raw judge replies reproduce the recorded labels and calibration checks. The original pilot and expansion are reported separately. The proposer ran in an individual session for each case. The judge ran in separate sessions with four cases each; it saw the tested variants, but not their outcomes or original proposal ranks.

The effort comparison replay uses the same scoring rules and judge setting as the expansion. It excludes cases without a returned proposal and pairs runs only on shared, scored cases. The `--partial` flag replays the documented incomplete coverage without filling in or crediting blocked cases. The procedure also verifies that the paired report and summary reproduce exactly.

The matched-model replay reconstructs the same blind matching sheets for the two new settings, verifies the recorded matches and calibration checks, and reproduces the comparison and coverage tables. It uses the exact cohort in the original comparison manifest and leaves the original result files intact. The matched tests use jointly scored cases and correct for multiple comparisons.

## Run new cases

Use GPT-6.2 Sol at `xhigh` for both proposal generation and matching, in separate sessions. Set `SOL_PROVIDER_MODEL` to the provider-prefixed Sol model identifier exposed in your environment. The commands below use the benchmark's portable CLI; no provider credentials are stored in this archive.

```sh
python3 -m winidea run --model "$SOL_PROVIDER_MODEL" --effort xhigh --name "GPT-6.2 Sol xhigh" \
  --out results/sol-new.jsonl --case slm-q03 --case slm-p02
python3 -m winidea judge results/sol-new.jsonl --judge "$SOL_PROVIDER_MODEL" --effort xhigh \
  --out results/sol-new-judged.jsonl
python3 -m winidea report results/sol-new-judged.jsonl
```

Use `--track quality` or `--track performance` to select an entire track, and add `--after 2026-10-31` (strictly later than this date) to the `run` or `report` command for the most recent publication cohort. Pre-July 2026 cases are marked retrospective in the catalog. A publication-date filter is **not** a verified knowledge cutoff or a test for memorization. When comparing models, hold the case set fixed, report each cohort separately, and account for shared studies and related comparisons.

## What the original pilot showed

Sol got **0/3 on Win@1 and 0/3 on Win@5**. The blind matcher also matched **9/9 calibration items**. Several proposed ideas were related but were not the measured design:

- **Adding capacity:** Sol proposed hashed bigram and trigram embeddings at the input, not the winning gated read-outs distributed across layers.
- **Selecting topology:** Its top idea grew a shallow stack; the measured winner began with a larger parent and learned which attention and feed-forward sublayers to remove as it trained.
- **64K training:** Sol's top idea used 16-token blocks. The study tried two, four, and eight; eight was the fastest measured variant. The pilot cannot establish whether 16 would be faster, slower, or worse for quality.

**Interpretation.** This is a one-response-per-case smoke test, not a statistical comparison. A winner is best among the alternatives tested under the stated setup. A match to no tested change is unscored, not necessarily a bad idea. Using a separate judge session hides the answer key; using the same model does not provide an independent judge *family*. Public evidence may have been in the model's training data; a publication date alone does not establish that a case is unseen. Serving and training throughput do not establish model quality.

Code license: Apache 2.0 (see `LICENSE`). Original studies are credited in the key and case notes.
