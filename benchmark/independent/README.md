# Does Reflect help after independent exploration?

**No reliable quality gain was established.** With the same three independent proposals and three more attempts per arm, filtered Reflect raised mean held-out NDCG@10 by 0.595% and won six of nine pairs. The absolute difference was +0.000440. Its paired 95% bootstrap interval was [−0.000518, +0.001617] and the exact two-sided p-value was 0.570. The interval including refit and user variation was [−0.000696, +0.001862].

| Metric | No KB | Filtered Reflect | Relative change |
|---|---:|---:|---:|
| Test NDCG@10 after three proposals | 0.071869 | 0.071869 | 0% by design |
| **Test NDCG@10 after six proposals** | **0.073954** | **0.074394** | **+0.595%** |
| Test Recall@10 | 13.070% | 13.162% | +0.70% |
| Test hit rate@10 | 14.584% | 14.709% | +0.86% |
| Best validation NDCG@10 after six proposals | 0.084714 | 0.084546 | −0.20% |
| Mean running-best validation NDCG@10 over six proposals | 0.083050 | 0.082921 | −0.16% |

**One pair drove the net gain.** In [pair 3](programs/A02/notes.md), Reflect flagged a risk in treating reviews on the same date as a basket. The agent shifted weight toward chronological transitions. That proposal won validation for all three Music models. The [unaided continuation](programs/A17/notes.md) kept the previous Music winner. The pair's overall test difference was +0.004455. In an exploratory [leave-one-pair-out check](results/sensitivity.csv), omitting this pair changed the mean effect to −0.083%. The primary estimate includes all nine pairs. The winning formula changed several weights together, so the gain cannot be attributed to a single signal.

**The KB contributed more critiques than new ideas.** The only new option that passed every filter was removing explicit popularity in 18 DNN cases. No agent cited that suggestion. The filter also showed 38 warnings about same-date links and 16 about recency. Four agents cited the same-date warning in 21 of 54 task decisions. Nine of those 21 proposals beat the independent winner on validation, and seven became the final choice. The remaining 33 decisions cited no KB item. These are self-reported uses across correlated tasks.

Both arms improved on the first-round validation winner in 42 of 54 cases. Of 162 follow-up proposals per arm, 82 unaided proposals and 70 assisted proposals beat that winner. The results give no evidence of faster search. Retain the independent round and keep each suggestion optional. The test offers no basis for reserving a trial for the KB.

## What changed

The earlier [two-arm evaluation](../agent_reflect/README.md) found a slower start when Reflect appeared before the first trial. This experiment protects that start by sharing exactly the same first-round programs and scores. It tests whether the agent benefits from evidence at the next decision. It cannot measure the effect of timing alone or prove that anchoring caused the earlier gap.

Nine fresh native GPT sessions each wrote three proposals without access to the KB. We copied each prefix into two separate workspaces and launched two new GPT sessions to continue it. There were 27 sessions in all. Each pair ran in the same batch with shuffled identifiers. Each agent started with no parent chat. All ran on a shared host with isolation by instruction. Both continuations received identical code, first-round plans, validation scores, tasks and a budget of three more proposals. Only the assisted continuation received the filtered evidence. Neither agent had a mandatory evidence trial. We did not match wall time or token count.

The scorer ranks the full unseen catalog on the 2014 Amazon five-core Musical Instruments and Digital Music datasets. It predicts the next review date's items. The two datasets have 811 and 4,788 eligible users. The three fixed five-epoch models are a GR decoder, an SLM using frozen title vectors and a DNN collaborative MLP. Agents change deterministic PyTorch reranking code. They cannot change training, add data or fit new parameters. The data and temporal splits have been studied before. We used the previous study's pinned features and new validation and refit seeds. These results measure search over rerankers. They tell us little about optimizer convergence or a new architecture.

## What passed the filter

The [protocol and filter](https://github.com/jaideepray1989/modelgrove/commit/59331de800a211be90e52d52d1a2a9f384ef40d3) were fixed locally before the continuations ran. The runner called `reflect(mode="critique")` on a validation-only ledger with 270 pilot and Patio records and the current independent results. Target and target-exposed external observations were excluded. The runner matched model, metric, direction, mixed reference and five epochs. Only the Patio experiments supplied matched external comparisons.

We mapped nine single-signal actions to the available features. We excluded product fields with less than 50% coverage. To check whether a formula used a signal, we zeroed its channel on 32 validation histories and checked for a logit change above 0.0001. We grouped centered and raw forms, adjusted the starting score consistently, and checked the learned contribution on all 486 task-level proposals. This heuristic can miss effects outside the sample and conflates some uses of a feature. Seeing a signal used in a bundle does not isolate its effect.

Reflect offered up to two untried alternatives supported by consistent gains on at least two seeds per matched comparison. It could also show one warning about an active decision with unfavorable or mixed evidence. Relevance and coverage cutoffs are heuristics. The narrow mapping can exclude useful ideas. Each agent could report one direct influence per task. A citation records what an agent said influenced a particular trial. Other proposals may also have been affected by reading the brief.

## Verification and uncertainty

We [locked the programs and winners](https://github.com/jaideepray1989/modelgrove/commit/69ec8a9f2f7e1c15d83196c74dba1d4ab6d16b6a) before scoring on test. We selected the best validation NDCG@10 at three and six attempts per task, including the starter and keeping the earliest winner on ties. The archive has 756 entries including starters and duplicated prefixes. All replayed with zero absolute error. The 162 independent proposals were shared. Each arm added 162 follow-ups.

The primary statistic is the change in mean test NDCG@10 after six attempts. We averaged equally over domains, families and five common refits within each session. We subtracted the no-KB mean from the Reflect mean within each pair and divided the mean difference by the no-KB mean for the relative effect. The exact two-sided sign-flip test covers all 512 assignments at a 5% threshold. The 95% percentile interval uses 10,000 paired bootstrap draws. The sensitivity interval also resamples refits and users within domains, sharing indices between arms. Only the nine pairs serve as independent units. All other outcomes are descriptive. The intervals do not account for new domains, model versions or alternative filters.

[Protocol](PLAN.md) · [Task](TASK.md) · [Prompt](PROMPT.txt) · [Plans and code](programs) · [Agent briefs and citations](results/decisions.json.gz) · [Validation archive](results/validation.jsonl.gz) · [Evidence use](results/usage.json) · [Paired outcomes](results/pairs.csv) · [Estimates](results/summary.json) · [Instruments](results/instruments.csv) · [Music](results/music.csv)

## Reproduce the comparison

From this directory with Python 3.12 and NumPy, the first two commands replay the selection, evidence and aggregate statistics. The extra local mask test is skipped until a full CPU replay. The last command runs the tests for the reusable adapter in the repository root.

```bash
python -m unittest test_study -v
python run.py aggregate
(cd ../.. && PYTHONPATH=tests python -m unittest test_critique)
```

For full CPU replay, start with a disposable clean checkout and the [pinned dependencies](../requirements.txt). Regenerate the embeddings, feature matrices and trained scores. Hash checks stop if the environment introduces numerical drift. Local per-user masks are regenerated from source, and the published scores are aggregates. The replay uses archived agent code. Running new agents would be a different experiment.

```bash
cd benchmark
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
bash fetch.sh
cd independent
python run.py inputs splits
python run.py inputs features
python run.py inputs val
python run.py evaluate val --workers 2
python usage.py
python run.py inputs test
mv results/audit.json .work/published-audit.json
python run.py evaluate test --workers 3
python run.py evaluate summary
python run.py aggregate export
python -m unittest test_study -v
```

For a new trial use a disposable checkout with an empty programs directory and only the input manifests in results. After building validation inputs run `python session.py setup`. Send [the prompt](PROMPT.txt) to each B session. Run `python session.py fork` when all nine starts are complete. Send the same prompt to fresh A sessions, scheduling both members of each pair together. Run `python lock.py` before replaying the validation programs and scoring test.
