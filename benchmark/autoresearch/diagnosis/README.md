# Diagnosis · AutoResearch

[All experiments](../README.md) · [Run this suite](../RESEARCH.md#diagnosis) · [Scoring](../SCORING.md) · 50 quality tasks

Identify the branch that loses information before testing a repair. The operator used the known cause to check the repair. These controlled probes share seven starter families.

On the first reference pack, 50 of 50 selected architectures met both practical thresholds and the paired-win criterion. Of those, 50 also met the interval criterion. **50 of 50 confirmed on both packs.** These measurements describe the reference experiments.

List the tasks with `python -m benchmark.autoresearch list --suite diagnosis`. Give participants only exported packets.

## Small language models

| Task | Architecture question | Metric | Selected model vs starter |
|---|---|---|---|
| `diagnosis.slm.probe-06ad32` | [Recover the trailer token of a framed message](quality/slm/probe-06ad32.md) | Log loss ↓ | Confirmed with interval support |
| `diagnosis.slm.probe-39ff9d` | [Complete the echo of a clocked protocol](quality/slm/probe-39ff9d.md) | Log loss ↓ | Confirmed with interval support |
| `diagnosis.slm.probe-73ada8` | [Predict the destination token for a queued message](quality/slm/probe-73ada8.md) | Log loss ↓ | Confirmed with interval support |
| `diagnosis.slm.probe-81a265` | [Complete a nested call with its return code](quality/slm/probe-81a265.md) | Log loss ↓ | Confirmed with interval support |
| `diagnosis.slm.probe-d6c09f` | [Infer the next instruction in a compact program](quality/slm/probe-d6c09f.md) | Log loss ↓ | Confirmed with interval support |
| `diagnosis.slm.probe-df8c84` | [Predict the argument token of a command](quality/slm/probe-df8c84.md) | Log loss ↓ | Confirmed with interval support |
| `diagnosis.slm.probe-e5bc24` | [Choose the continuation of a paged document](quality/slm/probe-e5bc24.md) | Log loss ↓ | Confirmed with interval support |
| `diagnosis.slm.probe-ea3588` | [Decode a consensus symbol from replicated packets](quality/slm/probe-ea3588.md) | Log loss ↓ | Confirmed with interval support |

## Generative retrieval

| Task | Architecture question | Metric | Selected model vs starter |
|---|---|---|---|
| `diagnosis.gr.probe-062286` | [Rank the next entry of a collaborative playlist](quality/gr/probe-062286.md) | NDCG@10 ↑ | Confirmed with interval support |
| `diagnosis.gr.probe-24eae9` | [Rank a returning shopper's next item](quality/gr/probe-24eae9.md) | NDCG@10 ↑ | Confirmed with interval support |
| `diagnosis.gr.probe-32a4c3` | [Rank an item after a short browsing session](quality/gr/probe-32a4c3.md) | NDCG@10 ↑ | Confirmed with interval support |
| `diagnosis.gr.probe-3a5fd1` | [Rank a pickup recommendation for a new visitor](quality/gr/probe-3a5fd1.md) | NDCG@10 ↑ | Confirmed with interval support |
| `diagnosis.gr.probe-88695a` | [Rank the next refill in a household catalog](quality/gr/probe-88695a.md) | NDCG@10 ↑ | Confirmed with interval support |
| `diagnosis.gr.probe-dba6f1` | [Rank the follow-on item after a mixed basket](quality/gr/probe-dba6f1.md) | NDCG@10 ↑ | Confirmed with interval support |
| `diagnosis.gr.probe-e0a810` | [Rank the next add-on in an equipment bundle](quality/gr/probe-e0a810.md) | NDCG@10 ↑ | Confirmed with interval support |

## Neural ranking and ads

| Task | Architecture question | Metric | Selected model vs starter |
|---|---|---|---|
| `diagnosis.dnn.probe-244f47` | [Decode a signed residual from a frozen representation](quality/dnn/probe-244f47.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.dnn.probe-45867a` | [Predict a comparison from twin latent codes](quality/dnn/probe-45867a.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.dnn.probe-4a9f50` | [Estimate a calibration term from a frozen network](quality/dnn/probe-4a9f50.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.dnn.probe-8118e2` | [Recover a correction to an embedding readout](quality/dnn/probe-8118e2.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.dnn.probe-d3ebf2` | [Predict an adjustment to a confidence estimate](quality/dnn/probe-d3ebf2.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.dnn.probe-e61bd6` | [Estimate the residual of a gated expert](quality/dnn/probe-e61bd6.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.dnn.probe-e99474` | [Estimate the correction to a prototype score](quality/dnn/probe-e99474.md) | RMSE ↓ | Confirmed with interval support |

## Computer vision

| Task | Architecture question | Metric | Selected model vs starter |
|---|---|---|---|
| `diagnosis.vision.probe-0bc072` | [Estimate material coverage from an inspection window](quality/vision/probe-0bc072.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.vision.probe-24ef7e` | [Estimate a registration adjustment from a fiducial](quality/vision/probe-24ef7e.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.vision.probe-326fa5` | [Estimate the correction for a woven pattern](quality/vision/probe-326fa5.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.vision.probe-690a34` | [Estimate a camera alignment correction](quality/vision/probe-690a34.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.vision.probe-74ce75` | [Estimate an optical exposure compensation](quality/vision/probe-74ce75.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.vision.probe-ab0a8e` | [Predict the correction for a cropped target](quality/vision/probe-ab0a8e.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.vision.probe-cf695c` | [Infer the required photographic correction](quality/vision/probe-cf695c.md) | RMSE ↓ | Confirmed with interval support |

## Tabular models

| Task | Architecture question | Metric | Selected model vs starter |
|---|---|---|---|
| `diagnosis.tabular.probe-0cb5da` | [Estimate a fee adjustment from a volume report](quality/tabular/probe-0cb5da.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.tabular.probe-10ae49` | [Estimate a reconciliation correction](quality/tabular/probe-10ae49.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.tabular.probe-1529ad` | [Estimate a ledger adjustment for exceptional activity](quality/tabular/probe-1529ad.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.tabular.probe-679ea7` | [Estimate a settlement residual from a compact record](quality/tabular/probe-679ea7.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.tabular.probe-80d230` | [Estimate a service adjustment from an intake form](quality/tabular/probe-80d230.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.tabular.probe-d15487` | [Estimate a sector-dependent demand adjustment](quality/tabular/probe-d15487.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.tabular.probe-f04ce3` | [Estimate the correction for a bilateral exchange](quality/tabular/probe-f04ce3.md) | RMSE ↓ | Confirmed with interval support |

## Time series

| Task | Architecture question | Metric | Selected model vs starter |
|---|---|---|---|
| `diagnosis.temporal.probe-15282b` | [Predict the controller action for a changing demand](quality/temporal/probe-15282b.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.temporal.probe-19c768` | [Estimate the correction applied by a servo](quality/temporal/probe-19c768.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.temporal.probe-36cb30` | [Estimate a reactor's temperature correction](quality/temporal/probe-36cb30.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.temporal.probe-55d6b8` | [Predict torque correction for coupled drive signals](quality/temporal/probe-55d6b8.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.temporal.probe-96ec0a` | [Estimate the delayed response of a control arm](quality/temporal/probe-96ec0a.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.temporal.probe-d3f408` | [Estimate relay stress from a transient trace](quality/temporal/probe-d3f408.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.temporal.probe-ee57da` | [Predict the load adjustment of a switched feeder](quality/temporal/probe-ee57da.md) | RMSE ↓ | Confirmed with interval support |

## Set models

| Task | Architecture question | Metric | Selected model vs starter |
|---|---|---|---|
| `diagnosis.sets.probe-04c782` | [Estimate the clearing adjustment in a small auction](quality/sets/probe-04c782.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.sets.probe-22a005` | [Estimate the balancing cost of a dispatch group](quality/sets/probe-22a005.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.sets.probe-a4929f` | [Estimate the net response of a panel array](quality/sets/probe-a4929f.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.sets.probe-ac4daf` | [Estimate a committee's settlement adjustment](quality/sets/probe-ac4daf.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.sets.probe-b7b4b2` | [Estimate exposure after pooling positions](quality/sets/probe-b7b4b2.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.sets.probe-c69a53` | [Estimate a correction from a distributed sensor fleet](quality/sets/probe-c69a53.md) | RMSE ↓ | Confirmed with interval support |
| `diagnosis.sets.probe-d507f6` | [Estimate the adjustment to a pooled capacity request](quality/sets/probe-d507f6.md) | RMSE ↓ | Confirmed with interval support |
