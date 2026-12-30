# Research memory for ML architecture questions

[Paired Astra Max evaluation](paired/README.md) · [Run or replay Plateau and Interactions](paired/runbook.md) · [Results for each of 49 tasks](paired/tables/paired.csv)

This is a standalone evidence reader for Instinct. It keeps the reusable library separate from candidate code, case shortlists, evaluation questions and held-out outcomes. It supports two distinct sources.

- The original literature notes describe a mechanism, its intended setting, a proposed test, a limitation and a paper URL. The 66 notes refer to 64 arXiv papers. Two papers have separate domain-specific notes.
- Synthetic experiment records come from 51 Search and Transfer tasks. The loader turns 544 paired validation comparisons into 255 groups with a common task, intervention and option pair. The groups keep per-seed gains and trial IDs, including negative evidence.

No model training, hosted memory service or API credentials are needed to inspect evidence or replay the diagnostic. A semantic reader is required to answer new free-text questions. The Python library does not contact a provider. You can supply your own coding agent, or connect a callback. Different readers can give different results.

## DNN and GR mechanisms

The [700-record architecture index](mechanisms.md) supports plan-aware retrieval and reflection with source-linked operators, failure modes and controls. It is separate from the historical snapshots below. See the [three-draw Astra Max comparison](../researchers/results/mechanism_memory/README.md) for all 14 DNN and GR tasks.

## Researcher interface

[Follow a FiLM example](../../docs/ranked-memory.md#predicting-normalized-load) from a two-plan question through reflection, implementation, ranking and validation.

The [Hard Discovery agent](../researchers/AGENT.md) gets two calls. It supplies a question to `recall` and passes the resulting snapshot-bound evidence to `reflect`. The agent owns the experiment history, design, code checks and replacement decision.

```python
from core.memory.research import ResearchMemory


def evidence_for(question, complete_json):
    memory = ResearchMemory("examples/research_memory/data", reader=complete_json)
    recalled = memory.recall(question)
    return memory.reflect(recalled)
```

Give each reader call a fresh context with just its JSON packet and return the parsed JSON response. For the installed package, import `ResearchMemory` from `instinct_core.memory.research`. The two evidence files live in this checkout. The older experiment ledger remains a separate facility.

## Use the expanded literature

[See the 35-task evaluation](../researchers/results/expanded_memory/README.md) with 105 matched draws per policy and an audit of which sources reached adaptation.

[Browse the full source index](literature.md) for 122 papers and 20 engineering posts. The optional supplement adds 78 sources. It extends the same question and reflection pipeline without changing the original diagnostic or the paired experiment history.

```python
from pathlib import Path

from core.memory.research import ResearchMemory


def expanded_memory(complete_json):
    data = Path("examples/research_memory/data")
    return ResearchMemory(data, reader=complete_json, supplement=data / "literature.json")
```

Pass the result as `memory` to the ranked researcher. Include both untested opening plans in the question, then adapt the retained evidence and check the proposal for relevance. The reader can return up to four references. Keep the primary paper for each applicable mechanism and add supporting sources only for concrete gaps. A post can suggest an implementation detail, a failure mode or a control. Only reviewed paper mechanisms can authorize code in the ranked agent. Empirical comparisons come exclusively from the existing history.

```sh
KB=examples/research_memory/data
python -m core.memory.knowledge "$KB" --supplement "$KB/literature.json" record covisit
python -m core.memory.knowledge "$KB" --supplement "$KB/literature.json" catalog
```

Use the same supplement for every stage of a request. Snapshot checks reject stale selections, changed evidence and reused identifiers. The reader works offline with the supplied notes and never downloads the linked material. To add your own notes, supply one JSON object keyed by unique IDs using the same fields as the bundled supplement. Use `kind` equal to `paper` for an arXiv abstract URL or `blog` for a direct HTTPS article URL. Give each engineering post a publisher and section. Keep hypotheses separate from published findings.

## Operator tools for inspecting packets

The following low-level commands are for inspecting the frozen diagnostic protocol. Researchers only need the interface above.

```sh
KB=examples/research_memory/data
python -m core.memory.knowledge "$KB" record partial
python -m core.memory.knowledge "$KB" record H019
python -m core.memory.knowledge "$KB" record -- -H019
python -m core.memory.knowledge "$KB" request "How could I fill irregular image holes without treating placeholder zeros as real pixels?" > request.json
```

Give a fresh reader only `request.json` and save its returned JSON object as `selection.json`. Selection can be empty. The request contains the complete directory of mechanisms and available interventions, without measured outcomes. The following creates a compact second packet containing only selected evidence.

```sh
python -m core.memory.knowledge "$KB" review request.json selection.json > review.json
```

Give another fresh reader only `review.json` and save its response as `reflection.json`. The final step checks the request and citations against the snapshot and attaches the original evidence.

```sh
python -m core.memory.knowledge "$KB" resolve request.json selection.json review.json reflection.json
```

Keep training data and test results out of the collection. Rebuild the snapshot and repeat the diagnostic after changing the KB.

## Understand the evidence

A historical ID such as `H019` is local to its snapshot. Prefix it with a minus sign for the reverse comparison. The stable source identity uses task, axis and canonical options. Reversal swaps the options, trial IDs and wins and losses, and negates the paired gains. A win requires both validation seeds to improve. A loss requires both to worsen. A tie or disagreement is mixed. Raw gains are signed so positive means better, including when the original metric is a loss. The alternative configurations may share trials. Counts describe these comparisons, never the chance of success on a new task.

The loader rejects duplicate trial pairs, nonfinite values and incomplete seed pairs. The response checker rejects unfamiliar IDs, duplicate or reversed duplicates, stale packets and sources borrowed from another question. Checksums detect accidental changes, they do not authenticate an author or execution time. A passing structural check cannot establish that a written claim is true or that subsequent model code implements the stated mechanism.

## Reproduce the diagnostic

The archived diagnostic covers the original 66 notes. Its original design manifest remains intact. Replay pins the compatible loader separately and verifies the complete sequence of original retrieval and reflection packets against a digest from the original loader. These historical scores do not measure precision or recall on the expanded library.

```sh
python -m examples.research_memory.diagnose --out results-local
python -m unittest discover -s tests -p 'test_knowledge.py'
python -m unittest discover -s tests -p 'test_memory_diagnostic.py'
```

This recomputes BM25, source matching, answer checks, confidence intervals and the strict score from frozen selections, answers and model judgments. It does not ask a model to regenerate the answers. The output includes one CSV row per question and full evidence in `traces.json`.

For a fresh run, use an empty folder and export packets in order. Give each packet to a fresh session. Save its raw JSON response as `output.json` alongside that packet before exporting the next stage.

```sh
python -m examples.research_memory.packets recall fresh
python -m examples.research_memory.packets reflect fresh
python -m examples.research_memory.packets grade fresh
```

Once all three stages have responses, score them with `python -m examples.research_memory.diagnose --fresh fresh --out fresh-results`.

The folders beginning with `r`, `f` and `g` contain retrieval, reflection and post-lock grading packets respectively. Never show a reader the diagnostic directory or a grading packet. The grading step uses the hidden rubric and belongs to the evaluation operator. See the [fixed protocol](diagnostics/protocol.md) for denominators and limitations. The agent sessions in this run shared model infrastructure and relied on instructions for isolation across the 25 questions in a packet.

## Provenance

The KB is the same frozen source snapshot used in the preceding Astra and Luna studies, with no prior Discovery task answers or generated source code. The empirical records were checked against [Instinct's verified synthetic archive](https://github.com/jaideepray1989/instinct/blob/9fadf3187880469f9781c8f4a592dc0fef54e02b/benchmark/combined/history.py). The original research remains with its respective authors. Each card links its source. Proposed ablations and transfer limitations are interpretations. See [the license](../../LICENSE) and [third-party notices](../../THIRD_PARTY.md).
