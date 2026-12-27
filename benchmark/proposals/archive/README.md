# IdeaBench — complete benchmark package

This archive contains **99 published cases** (72 original and 27 SLM), their measured answer keys, and **297 authored judge-calibration items**. Earlier releases repeat some of this data; do not add their case counts together. The SLM suite includes the original three-case pilot.

## Start here

| Location | What it contains |
|---|---|
| `original/` | Original WinningIdeaBench: datasets, five recorded model settings, judgments and calibration, full and post-October reports, code, and tests |
| `original-rejudge/` | Separate Sol rejudge of the original benchmark: blind judging sheets, raw labels, mapping key, scored rows, analysis, and replay |
| `slm/` | Canonical SLM datasets and code, original pilot, full Sol evaluation, Opus effort comparison, and latest matched-model comparison |
| `run-evidence/` | Exact saved SLM proposer questions and replies, blind judge materials, and a clearly separated interim checkpoint |
| `release-archives/` | All six intact release ZIPs, from the original benchmark to the latest matched-model results |
| `authoring/` | Draft and reserve cases, authoring notes, and builders; `draft-case-map.jsonl` maps draft IDs to final release IDs |
| `manifest.json` and `published-case-index.jsonl` | Machine-readable inventory and index of the published case IDs |

## Replay and verify

From this directory, run `python3 verify.py`. It checks SHA-256 hashes, validates datasets and reproduces the original reports, the separate Sol rejudge, and all four SLM reports from saved results. It also runs both test suites. No network, model calls, or credentials are needed. Use `python3 verify.py --checksums-only` for just the integrity and dataset checks.

For the latest model comparison, open `slm/results/matched-models/report.md`. The twelve-case matched cohort and the historical twenty-four-attempt coverage scorecard are separate. Blocked/missing responses are not measured losses. The two new settings ran only on the matched cohort.

For a new blind run, pass **only the selected suite's `data/cases.jsonl` inputs** to proposers. Do not expose keys, fixture labels, source catalogs, previous replies, or this full bundle to a proposer. Judges map ideas to tested alternatives; published measurements determine the winner. Publication dates do not prove a model had not seen a study.

The authoring area also contains 35 draft expansion candidates, of which 11 were not released; these are not scored additions. The portable assembly tools keep newly built candidate datasets separate from released data.

The bundle preserves recorded benchmark files and source references, not full third-party papers, provider logs, or unreadable archive revisions. The underlying benchmark editions retain their own licenses and attributions.
