# WinningIdeaBench

Can a model name the change that actually won?

Each case describes a real ML engineering situation: the system, its numbers and its constraints. The model lists five changes, best first. It scores when the list contains the change that gave the largest measured gain when a real team tried several. There are 72 cases:

| Group | Cases | Tested changes | Covers |
|---|---|---|---|
| Quality: recommender, ads and search | 32 | 132 | click models, retrieval, reranking, generative recommenders, query expansion |
| Quality: ML-bench-style tasks | 22 | 90 | MLE-bench (3 cases), Kaggle and other competitions, public benchmarks: tabular, image, audio, text |
| Performance | 18 | 75 | training, serving, compile time, recovery |

Every source was published from July 2026 on, after the stated knowledge cutoffs of Claude Opus 5.5 (June 2026), GPT-6.3 Astra (May 2026) and GPT-6 Astra (April 2026). MAI Code 2 Flash has no published cutoff. Claude Opus 5.6's cutoff is October 2026, so only the 30 cases published after that month are sure to be new to it; `report --after 2026-10-31` scores those alone. There are two exceptions. q37 to q39 are old public Kaggle competitions, so only their measurements are new. q53 was submitted to arXiv on 3 June 2026 and announced in August.

## Run it

Python 3, standard library only.

```bash
python3 -m winidea validate
python3 -m unittest discover -s tests
bash scripts/compare.sh              # Opus vs Astra vs Flash through the GitHub Copilot CLI, about 800 calls
SAMPLES=3 bash scripts/compare.sh    # about 2,100 calls; use this before drawing conclusions
```

If something fails, run the same command again: finished `run` and `judge` calls are skipped. To run the steps one at a time, or on other models:

```bash
python3 -m winidea run --model anthropic:claude-opus-5-5 --effort high --name Opus --out results/opus.jsonl
python3 -m winidea check-judge --judge openai:gpt-6.1-sol --judge anthropic:claude-sonnet-5-5
python3 -m winidea judge results/opus.jsonl --judge openai:gpt-6.1-sol --judge anthropic:claude-sonnet-5-5 --out results/judged.jsonl
python3 -m winidea report results/judged.jsonl
```

`report` also takes `--after YYYY-MM-DD` (only cases published later) and `--versus A B` (compare two models over all their efforts, for runs named `A xhigh`, `B xhigh` and so on).

| Prefix | Route | Credentials |
|---|---|---|
| `copilot:` | GitHub Copilot CLI with its built-in tools denied, run in an empty directory. Turn off any MCP servers you added yourself | `copilot login` |
| `anthropic:` | Anthropic Messages API | `ANTHROPIC_API_KEY` |
| `openai:` | OpenAI Responses API, or a compatible one | `OPENAI_API_KEY`, `OPENAI_BASE_URL` |
| `chat:` | Any OpenAI-compatible chat API | `OPENAI_API_KEY`, `OPENAI_BASE_URL` |
| `replay:` | Replies made elsewhere, as JSONL with `case_id`, `sample`, `text` | none |

## Scoring

1. The model sees the situation, objective and constraints. It never sees the list of tested changes.
2. A judge model maps each idea to one of the tested changes, or to none. It does not see effects, the winner or which model wrote the idea. With two judges, a match counts only when both agree.
3. The rest is arithmetic on published measurements.

| Metric | Meaning |
|---|---|
| Win@1 | The first idea is the winning change |
| Win@5 | The winning change is anywhere in the five |
| MRR | 1 / rank of the first winning idea, averaged |
| Gain@5 | Best measured gain among the five ideas, as a share of the winner's gain |
| Duds | Share of ideas that match a change measured as useless or harmful |
| Untested | Share of ideas that match nothing the team tested. They score nothing, but could still be good |

Compare models on Win@1 and MRR first: Win@5 leaves a strong model less room. Intervals resample cases. `report` prints each group and the paired differences between models.

## Results so far

Claude Opus 5.6 against Claude Opus 5.5, at `xhigh` and `max` effort, one reply per case. Opus 5.5 at its default effort, `medium`, is there for reference. GPT Astra and MAI Code 2 Flash have not been run.

| Model and effort | Cases scored | Win@1 (95% CI) | Win@5 (95% CI) | Gain@5 (95% CI) | MRR | Output tokens | Seconds |
|---|---|---|---|---|---|---|---|
| Opus 5.6 max | 68 | 63% (51-75) | 91% (84-97) | 95% (91-99) | 0.74 | 31,600 | 284 |
| Opus 5.6 xhigh | 70 | 59% (47-70) | 87% (79-94) | 93% (89-98) | 0.71 | 2,000 | 48 |
| Opus 5.5 max | 70 | 47% (36-59) | 79% (69-87) | 85% (78-92) | 0.60 | 48,200 | 477 |
| Opus 5.5 xhigh | 70 | 49% (37-60) | 79% (69-87) | 86% (78-93) | 0.61 | 2,800 | 54 |
| Opus 5.5 medium | 70 | 50% (39-61) | 77% (67-87) | 86% (79-92) | 0.61 | 1,100 | 23 |

Tokens and seconds are medians per case. For scale, a random pick from the tested changes, a list the model never sees, would get a Win@1 of 29%. Tables per group are in `results/report.md`.

Opus 5.6 minus Opus 5.5 in points, on the same cases, averaged over `xhigh` and `max`:

| Cases | n | Win@1 (95% CI), p | Win@5 (95% CI), p | Gain@5 (95% CI), p |
|---|---|---|---|---|
| All | 70 | +13 (+5 to +21), p=0.01 | +11 (+4 to +18), p<0.01 | +9 (+4 to +15), p<0.01 |
| Published after October 2026 | 30 | +10 (-3 to +25), p=0.27 | +5 (+0 to +12), p=0.25 | +4 (+0 to +9), p=0.13 |

- **Opus 5.6 is ahead, but part of the lead may be memory.** Its training data runs to October 2026, so it may have seen 40 of the 70 sources. Opus 5.5's ends in June. On the 30 cases neither can have seen, the lead is smaller and could be noise. Opus 5.6 solved five cases at both efforts that Opus 5.5 missed at all three (q04, q42, q45, q51, p03), and all five are among the older 40. Those answers show no clear sign of recall, which does not rule it out.
- **`max` did not measurably beat `xhigh`** for either model, at 16 to 17 times the output tokens.

To print these comparisons:

```bash
python3 -m winidea report results/judged.jsonl --versus "Opus 5.6" "Opus 5.5"
python3 -m winidea report results/judged.jsonl --versus "Opus 5.6" "Opus 5.5" --after 2026-10-31
```

How the runs were made, on 2026-12-25 (`medium`) and 2026-12-26 (the rest):

- Each reply came from its own agent session, not from the API. Session logs confirm the model and effort served, and that each run only read its prompt and wrote its reply.
- Four cases have gaps. q06 and p07 were left out because the judge's provider had blocked its reply to them before. Opus 5.6's replies to p04 and p13 at `max` were blocked by a content filter and not retried.
- The judge was Claude Opus 5.6 at `max`, **which is also a contestant**. For each case it saw the ideas of all five runs in one shuffled list, without model names. It agreed with the key on all 210 calibration items, but those are clear-cut. It repeated 341 of 350 labels from an earlier judging of the `medium` replies (`results/opus-5.5-medium.judged-alone.jsonl`).
- The assistant that built the benchmark read the calls that decide a Win@1 or Win@5 difference between the four `xhigh` and `max` runs, in 28 cases, and changed none. Eight were borderline: p03 and q36 at both efforts, q16, q32 and p15 at `max` for Opus 5.5, and q31 at `max` for Opus 5.6. If all eight went Opus 5.5's way, the lead would be 8 points on Win@1 (p=0.06) and 8 on Win@5 (p=0.03) over all cases, and 3 and 2 points on the 30 newer ones.

## Data

| File | Contents |
|---|---|
| `data/cases.jsonl` | What the model sees |
| `data/answers.jsonl` | Tested changes with measured effects, the winner, source link, supporting quotes and caveats |
| `data/judge_gold.jsonl` | 216 labelled ideas for checking a judge |

Each case comes from one public paper, engineering post, competition write-up or experiment log that measured several changes on the same system. q37 to q39 share a source. Situations are paraphrased and name neither the source nor the fix. All 291 supporting quotes were matched word for word against the source text.

`design` says how effects were measured: added alone, removed from the full system, added in sequence, or compared head to head. Effects are only comparable within a case.

## Limits

- **Small.** In simulation, one sample per case detects a Win@1 gap of 22 to 24 points between two models about 80% of the time. Three samples detect 12 to 18 points.
- **The three MLE-bench cases partly test memory.** In q38 both Opus models used the competition's real column names, known from published solutions and not in the prompt. Leaving q37 to q39 out changes the lead of Opus 5.6 by at most 1 point. Their ideas were also written by Claude Fable 5.1 and Kimi K3, which may favour related models.
- **"Winning" means best of what that team tested**, on their system. A better idea may exist, and a different system may rank the changes differently.
- **The key has had no human review.** An AI assistant wrote the cases, key and calibration items from the sources. Check them before relying on small differences.
- **Some measurements are weak.** p11 is a simulation, p14 compares different builds, p15's second effect is an analytic bound, q31's second effect is derived, q36's winner also includes distillation, q42 comes from a competitor's summary, and several sources report single runs. See `notes` in each answer.
- **Situations include the facts a first look would turn up**, so some cases are easier than the real problem was. In eight of the 36 cases added last (q20, q23 to q28, q42), the situation mentions the resource the winning change uses, such as other users' clicks or a slower, more accurate model. The five runs found the winner in 7 or 8 of those 8, against 18 to 22 of the other 28.
- **The answers are public.** Rows carry a canary string. For newer models, use `report --after YYYY-MM-DD` with the model's knowledge cutoff.
- **Content filters** can block replies on LLM-training cases. Those cases stay unscored, and the report shows how many were scored.

## Adding a case

Add one line each to `cases.jsonl` (with its `track` and `group`) and `answers.jsonl`, and a few labelled ideas to `judge_gold.jsonl`. Run `validate`, and update the case counts in the tests. A good case has one public source, at least two measured changes, a winner outside the noise, and a situation that does not give the fix away.

## Related work

- [arXiv 2610.22599](https://arxiv.org/abs/2610.22599): predicting the outcomes of 288 ideas on MLE-bench tasks. q37 to q39 use its published measurements
- [arXiv 2605.21491](https://arxiv.org/abs/2605.21491): picking the better of two research ideas
- [arXiv 2609.00747](https://arxiv.org/abs/2609.00747): IdeaForecastBench, forecasting the ideas of later papers

Here the model has to come up with the idea itself, and the answer is a measured effect.

## Licence

Code: Apache 2.0, see `LICENSE`. Data: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The sources belong to their authors; only short quotes are included. The measurements behind q37 to q39 come from [autolab-ai/EV-estimation](https://github.com/autolab-ai/EV-estimation) (MIT).
