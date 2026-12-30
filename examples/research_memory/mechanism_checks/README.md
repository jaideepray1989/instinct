# Independent mechanism diagnostics

Freeze all mechanism records before model inference. Four separate author contexts create disjoint blind panels. Within each sublibrary reserve up to two engineering posts and six explicit adaptations, then sample remaining targets without replacement using the [published sampling procedure](../mechanism_diagnostics.py). Each author sees 34 source notes and no Discovery cases, outcomes or retrieval decisions. The panel contains 112 single-target questions, 12 pairs and 20 unsupported questions. The exact reference set is fixed before answers. Questions include architecture design, plan gaps and failure analysis. Report specificity limitations where nearby mechanisms are also defensible.

A new researcher reads the public question and family directory plus lexical suggestions, with no answer key. Record their cited retrieval IDs. Evaluate exact source micro precision and recall, top-ten recall, exact set and unsupported abstention. Keep the lexical-only results separately. Never give credit for citations outside the specified set in exact-ID metrics.

Independently, a new reader reflects on the question, the reference records and a plausible distractor, shuffled. Unsupported items receive distractors only. Mask IDs behind random-looking aliases. Separate evaluators see the question, attached sources, answers and sealed rubric. Require a grounded answer, the decisive mechanism or an explicit abstention, a meaningful risk and a controlled test. Score exact citations independently. A strict pass requires a correct source set, substantive correctness, faithfulness and an actionable check. Thresholds of interest include at least 90% recall and precision and 90% reflection correctness. Retain failures. No tuning on these panels. Results measure a specific reader with these curated questions, not exhaustive coverage or human grading.

Begin the architecture comparison only after both diagnostics have been checked and recorded. Hold the memory snapshot fixed and exclude diagnostic questions and answers from the benchmark input.

## Results on the frozen panel

| Domain | Questions | Lexical R@10 | Reader precision | Reader recall | Strict reflection |
| --- | ---: | ---: | ---: | ---: | ---: |
| DNN | 72 | 91.2% | 95.8% | 100% | 94.4% |
| GR | 72 | 86.8% | 100% | 100% | 94.4% |
| Both | 144 | 89.0% | 97.8% | 100% | 94.4% |

The 144 questions reference 136 distinct records across 124 supported questions. Independent Astra Max readers returned all 136 and three additional IDs. They declined all 20 unsupported requests. Exact retrieval was 141/144. A different Astra Max context reflected on reference evidence and distractors without seeing the retrieval reply. The reflection included eight extra citations across eight questions. Four new grading contexts accepted all responses on the four substantive criteria. Strict success requires all four judgments and the exact source set, giving 136/144.

The lexical top ten uses BM25 and sparse term and trigram similarity. The reader can scan the full family index. Its top ten combines the selected records with lexical candidates to fill the remaining places. It is not a separate retrieval model. The references were sampled from the library. Question writers saw the target notes and model graders share a model family with the readers. High performance on these questions is no guarantee of equivalent recall in arbitrary research traffic. Reflection accuracy here is conditional on access to the reference material.

From the repository root run `python -m examples.research_memory.mechanism_diagnostics`. This reconstructs the target sample and recomputes the lexical ranks, source selection and grading metrics using the recorded responses. It does not invoke an inference provider. The [panel](panel.json) includes answers and grading criteria and must stay outside the search index. See [metrics](metrics.json) and [source metadata verification](sources.csv).
