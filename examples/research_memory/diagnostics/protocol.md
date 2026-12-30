# Standalone memory diagnostic

This is a source retrieval and reflection test, independent of the Instinct architecture tasks. No Discovery data, task shortlists, generated alternatives or target results are in the retrieval index. Freeze the source snapshot, model instructions, scoring rules and predictions in order. Do not tune on this panel. Preserve errors and score every prompt. If a target is missed, a later improvement needs a new independently authored panel for confirmation.

## Panel

Three fresh author sessions work independently from the source records. They have no access to search, inference outputs or each other's questions. Before inference, seal 200 English questions with required evidence identifiers and a grading criterion for each. Expect one prompt per 66 paper notes, 34 scenario questions, 30 comparisons, 40 historical questions including at least 10 multi-comparison questions, and 30 unsupported requests. Mix the questions across batches. Check counts and schema before release. Do not remove, rescore or replace hard questions after looking at predictions.

## Runs

- Control. Use Instinct BM25 over text from the same notes and history groups. Return the highest scoring item if lexical overlap exists. This is a transparent reference, not a simulation of an earlier researcher.
- Recall. Give a fresh coding-agent reader the source directory (paper mechanisms, titles and scopes, experimental interventions) and question text only. It may request zero to four records without knowing the expected number. Only score the actual returned set. Hide evidence outcomes until after selection.
- Reflection. A separate reader receives the question and selected records only. It must either give an evidence-based answer and a useful check or limitation, or state what is missing. It may drop irrelevant evidence, never add new IDs. Compute historical counts directly from the archived paired contrasts. Keep both directions of an intervention available. Check record membership, directions, returned citations and schema. A failed parse may be repaired without revealing the labels. Log any such repairs.
- Grading. After locking both rounds, separate reviewer contexts receive question, answer, cited content and the prewritten rubric, without system names, expected IDs, aggregate scores or thresholds. Judge whether the answer is grounded, handles the distinction or direction correctly and offers an applicable check or qualification. Mark unsupported requests correct only with an appropriate abstention. Report the semantic judgment separately from reference matching. This is model review, not an independent human study.

## Measures

The primary cutoffs are at least 90% each for micro precision and recall of the selected source set. Also show whether both reach 95%. Compare on exact source IDs. Domain-specific notes on the same paper are different references. History is grouped by donor, varied axis and unordered option pair. Reversing a comparison keeps its source ID. The answer must still get its direction right. Do not give credit for an unrelated citation to a similar idea.

Pool intersections across questions. Precision divides by all returned references, including those from unsupported questions. Recall divides by all required references, including those missed by abstention. Report exact sets, macro precision and recall on supported questions (empty predictions score zero), the unsupported abstention rate and separate slices. Calculate the same ID metrics on the final citations. Count strict reflection success only if the retrieved set and cited set both match exactly and the graded response passes. Use a 95% percentile interval from 10,000 paired question resamples with seed 1937. These intervals describe variability across these questions and do not include model reruns or real user traffic.

This diagnostic measures a reader-assisted memory system. The local index alone does not perform language understanding. The query authors, readers and graders are instructed in separate model contexts, potentially from the same model family. There is no claim of model independence or a training benefit.
