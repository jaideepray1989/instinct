# How can a multilingual transcript assign words to speakers more accurately?

[Research Proposals](../../README.md) › [Quality](../README.md) › [Audio and speech](README.md) · Original archive · `q48-who-said-what`

## Problem

A challenge system writes down who said what in multilingual conversations. An open-source diarization model finds when each speaker talks, a large speech model transcribes, an aligner adds word times, and each word goes to the speaker who is active at its midpoint. The error rate that counts both words and speakers (tcpMER) is 22.8%; a single end-to-end model fine-tuned for the challenge gets 16.3%. The diarization model is used as downloaded. Challenge conversations with speaker labels are available for training.

**Objective** · Lower tcpMER.

### Constraints

- Keep the pipeline of separate models.
- The speech recogniser and the aligner stay unchanged.

## Measured results

Fine-tuning the speaker detection model on challenge conversations was the first change. It cut the combined word and speaker error rate from 22.78% to 16.40%, down 6.38 percentage points.

- **Metric** · tcpMER (%)
- **Comparison** · Successive changes in a pipeline
- **Effect** · points of tcpMER removed by each change, added in sequence

| ID | Intervention | Effect |
|---|---|---:|
| A | **Fine-tune the diarization model on the challenge's conversations** · Winner | **+6.38** |
| B | Better speaker embeddings and clustering | +0.29 |
| C | Assign words by overlap | +0.39 |
| D | Cut the audio for the recogniser by speaker turns | +0.31 |

**Limits** · Second place in the challenge. Submitted 24 July 2026.

## Interventions

### A. Fine-tune the diarization model on the challenge's conversations

Adapt the network that detects which speaker is active when (for example local end-to-end diarization) to the target data.

### B. Better speaker embeddings and clustering

Replace the speaker embedding extractor and the scoring model used to cluster speakers.

### C. Assign words by overlap

Give each word to the speaker with the largest time overlap, with a fallback to the nearest segment.

### D. Cut the audio for the recogniser by speaker turns

Use diarization instead of voice activity detection to split the audio before transcription.

<details>
<summary>Evidence excerpts from the archive</summary>

- `reduces tcpMER from 22.78% to 16.40%`
- `reduces tcpMER from 16.40% to 16.01%`
- `reduces tcpMER from 16.01% to 15.72%`
- `reduces tcpMER from 15.72% to 15.41%`

</details>

## Sources

- [Transsion's Speaker-Attributed Multilingual ASR System for the MLC-SLM 2026 Challenge](https://arxiv.org/abs/2609.20833) · 2026-09
  - Table 1 and Section 4.2
- [Case prompt](../../../archive/original/data/cases.jsonl#L48) · [Answer key](../../../archive/original/data/answers.jsonl#L48)

Instinct adapted the [WinningIdeaBench](../../../archive/original/README.md) data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adding a title, a summary and a results table. The cited sources and quotations retain their own terms.

---

[← q44-bat-calls-few-labels](q44-bat-calls-few-labels.md) · [All cases](../../README.md) · [q39-author-identification →](../nlp/q39-author-identification.md)
