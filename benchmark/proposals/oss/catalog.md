# OSS case catalog

This page reveals the winners. Give proposers only the [blind cases](data/cases.jsonl).

Each ID opens its case page. Each decision links to its prompt. Each winner links to the answer and its matching rules. The last column links to the raw scores and counts how often the mean winner placed first, including ties. Arrows indicate the preferred metric direction. Values are rounded for display.

## Recommendation and retrieval

[Experiment code](experiments/ranking.py)

| Case | Decision | Metric | Baseline | Winning change | Result | First |
|---|---|---|---:|---|---:|---:|
| [oss-q001](../cases/quality/dnn/oss-q001.md) | [Next-item ranker family](data/cases.jsonl#L1) | NDCG@10 ↑ | 0.0346739 | [Shared title and ID tower](data/answers.jsonl#L1) | 0.0650164 | [3/3](data/measurements.jsonl#L1) |
| [oss-q002](../cases/quality/dnn/oss-q002.md) | [Collaborative tower parameter allocation](data/cases.jsonl#L2) | NDCG@10 ↑ | 0.0388087 | [Item weight tying](data/answers.jsonl#L2) | 0.0403318 | [2/3](data/measurements.jsonl#L2) |
| [oss-q003](../cases/quality/gr/oss-q003.md) | [Generative retrieval architecture](data/cases.jsonl#L3) | NDCG@10 ↑ | 0.0309923 | [Gated recurrent summary](data/answers.jsonl#L3) | 0.043575 | [3/3](data/measurements.jsonl#L3) |
| [oss-q004](../cases/quality/slm/oss-q004.md) | [Text-aware matching geometry](data/cases.jsonl#L4) | NDCG@10 ↑ | 0.0650164 | [Normalized softmax](data/answers.jsonl#L4) | 0.0672772 | [2/3](data/measurements.jsonl#L4) |
| [oss-q005](../cases/quality/gr/oss-q005.md) | [Inference priors for film retrieval](data/cases.jsonl#L5) | NDCG@10 ↑ | 0.0373197 | [Balanced pair votes](data/answers.jsonl#L5) | 0.141204 | [3/3](data/measurements.jsonl#L5) |
| [oss-q006](../cases/quality/dnn/oss-q006.md) | [Catalog metadata for garden product ranking](data/cases.jsonl#L6) | NDCG@10 ↑ | 0.0743783 | [Description centroid](data/answers.jsonl#L6) | 0.0772177 | [3/3](data/measurements.jsonl#L6) |
| [oss-q007](../cases/quality/search/oss-q007.md) | [Playbook indexing fields](data/cases.jsonl#L7) | NDCG@3 ↑ | 0.414681 | [Explanation](data/answers.jsonl#L7) | 0.540334 | [4/5](data/measurements.jsonl#L7) |
| [oss-q008](../cases/quality/search/oss-q008.md) | [Technical vocabulary matching](data/cases.jsonl#L8) | NDCG@3 ↑ | 0.568358 | [Character fragments](data/answers.jsonl#L8) | 0.695949 | [4/5](data/measurements.jsonl#L8) |
| [oss-q009](../cases/quality/search/oss-q009.md) | [Source term frequency saturation](data/cases.jsonl#L9) | NDCG@3 ↑ | 0.500171 | [Sublinear TF](data/answers.jsonl#L9) | 0.539571 | [4/5](data/measurements.jsonl#L9) |
| [oss-q010](../cases/quality/search/oss-q010.md) | [Index augmentation for code search](data/cases.jsonl#L10) | NDCG@3 ↑ | 0.500171 | [Evidence assertions](data/answers.jsonl#L10) | 0.560807 | [4/5](data/measurements.jsonl#L10) |
| [oss-q011](../cases/quality/search/oss-q011.md) | [Compressed code embeddings](data/cases.jsonl#L11) | NDCG@3 ↑ | 0.308322 | [Sign code](data/answers.jsonl#L11) | 0.565301 | [4/5](data/measurements.jsonl#L11) |
| [oss-q012](../cases/quality/search/oss-q012.md) | [Disambiguating playbooks within a topic](data/cases.jsonl#L12) | NDCG@3 ↑ | 0.226343 | [Playbook questions](data/answers.jsonl#L12) | 0.4199 | [3/5](data/measurements.jsonl#L12) |
| [oss-q013](../cases/quality/search/oss-q013.md) | [Repository selection for pooled code search](data/cases.jsonl#L13) | NDCG@3 ↑ | 0.343609 | [Global search](data/answers.jsonl#L13) | 0.440893 | [3/5](data/measurements.jsonl#L13) |
| [oss-q014](../cases/quality/recsys/oss-q014.md) | [Nonstationary bestsellers](data/cases.jsonl#L14) | NDCG@10 ↑ | 0.239967 | [Exponential weighting](data/answers.jsonl#L14) | 0.715326 | [5/5](data/measurements.jsonl#L14) |
| [oss-q015](../cases/quality/recsys/oss-q015.md) | [Session continuation](data/cases.jsonl#L15) | NDCG@10 ↑ | 0.0700592 | [Forward links](data/answers.jsonl#L15) | 0.529175 | [5/5](data/measurements.jsonl#L15) |
| [oss-q016](../cases/quality/recsys/oss-q016.md) | [User intent drift](data/cases.jsonl#L16) | NDCG@10 ↑ | 0.108281 | [Geometric history](data/answers.jsonl#L16) | 0.392348 | [5/5](data/measurements.jsonl#L16) |
| [oss-q017](../cases/quality/recsys/oss-q017.md) | [Multi-action personalization](data/cases.jsonl#L17) | NDCG@10 ↑ | 0.553481 | [Graded feedback](data/answers.jsonl#L17) | 0.693583 | [5/5](data/measurements.jsonl#L17) |
| [oss-q018](../cases/quality/ads/oss-q018.md) | [Click-through estimation](data/cases.jsonl#L18) | NDCG@10 ↑ | 0.559837 | [Empirical rate](data/answers.jsonl#L18) | 0.836338 | [5/5](data/measurements.jsonl#L18) |
| [oss-q019](../cases/quality/recsys/oss-q019.md) | [Rating offsets in collaborative filtering](data/cases.jsonl#L19) | NDCG@10 ↑ | 0.35236 | [User residual](data/answers.jsonl#L19) | 0.67646 | [5/5](data/measurements.jsonl#L19) |
| [oss-q020](../cases/quality/recsys/oss-q020.md) | [Cold-start item factors](data/cases.jsonl#L20) | NDCG@10 ↑ | 0.330597 | [Ridge map](data/answers.jsonl#L20) | 0.851045 | [5/5](data/measurements.jsonl#L20) |
| [oss-q021](../cases/quality/search/oss-q021.md) | [Token interaction for passage retrieval](data/cases.jsonl#L21) | NDCG@10 ↑ | 0.255652 | [Per-query-token maxima](data/answers.jsonl#L21) | 0.79048 | [5/5](data/measurements.jsonl#L21) |
| [oss-q022](../cases/quality/recsys/oss-q022.md) | [Category diversity in a recommendation slate](data/cases.jsonl#L22) | category recall@10 ↑ | 0.529143 | [Category exclusion](data/answers.jsonl#L22) | 0.997143 | [5/5](data/measurements.jsonl#L22) |
| [oss-q023](../cases/quality/search/oss-q023.md) | [Approximate vector candidate generation](data/cases.jsonl#L23) | NDCG@10 ↑ | 0.303296 | [Two probes](data/answers.jsonl#L23) | 0.454606 | [4/5](data/measurements.jsonl#L23) |
| [oss-q024](../cases/quality/recsys/oss-q024.md) | [Item similarity under broad browsing](data/cases.jsonl#L24) | NDCG@10 ↑ | 0.297815 | [Inverse size](data/answers.jsonl#L24) | 0.987934 | [5/5](data/measurements.jsonl#L24) |
| [oss-q025](../cases/quality/ads/oss-q025.md) | [Contextual offer reranking](data/cases.jsonl#L25) | NDCG@10 ↑ | 0.513432 | [Absolute gap](data/answers.jsonl#L25) | 0.996562 | [5/5](data/measurements.jsonl#L25) |
| [oss-q026](../cases/quality/search/oss-q026.md) | [Reranker training negatives](data/cases.jsonl#L26) | NDCG@10 ↑ | 0.62183 | [Full uniform sampling](data/answers.jsonl#L26) | 0.792233 | [5/5](data/measurements.jsonl#L26) |

## Tabular models

[Experiment code](experiments/tabular.py)

| Case | Decision | Metric | Baseline | Winning change | Result | First |
|---|---|---|---:|---|---:|---:|
| [oss-q027](../cases/quality/tabular/oss-q027.md) | [Ensembling unstable cultivar trees](data/cases.jsonl#L27) | Brier score ↓ | 0.2 | [Random forest](data/answers.jsonl#L27) | 0.0506348 | [3/5](data/measurements.jsonl#L27) |
| [oss-q028](../cases/quality/tabular/oss-q028.md) | [Supervised compression of assay features](data/cases.jsonl#L28) | log loss ↓ | 0.142004 | [Discriminant axes](data/answers.jsonl#L28) | 0.0349736 | [5/5](data/measurements.jsonl#L28) |
| [oss-q029](../cases/quality/tabular/oss-q029.md) | [Covariance modeling for flower species](data/cases.jsonl#L29) | log loss ↓ | 0.241981 | [Class-specific covariance](data/answers.jsonl#L29) | 0.0688649 | [4/5](data/measurements.jsonl#L29) |
| [oss-q030](../cases/quality/tabular/oss-q030.md) | [Learning from unannotated specimens](data/cases.jsonl#L30) | accuracy ↑ | 0.8 | [Graph label spreading](data/answers.jsonl#L30) | 0.817778 | [3/5](data/measurements.jsonl#L30) |
| [oss-q031](../cases/quality/tabular/oss-q031.md) | [Screening redundant diagnostic features](data/cases.jsonl#L31) | ROC AUC ↑ | 0.982418 | [ANOVA screen](data/answers.jsonl#L31) | 0.995064 | [4/5](data/measurements.jsonl#L31) |
| [oss-q032](../cases/quality/tabular/oss-q032.md) | [Probability estimates from discriminative margins](data/cases.jsonl#L32) | Brier score ↓ | 0.0317576 | [Isotonic calibration](data/answers.jsonl#L32) | 0.0259056 | [4/5](data/measurements.jsonl#L32) |
| [oss-q033](../cases/quality/tabular/oss-q033.md) | [Class imbalance in a labeled specimen archive](data/cases.jsonl#L33) | balanced accuracy ↑ | 0.910937 | [Balanced class weights](data/answers.jsonl#L33) | 0.938143 | [4/5](data/measurements.jsonl#L33) |
| [oss-q034](../cases/quality/tabular/oss-q034.md) | [Probability transport under label shift](data/cases.jsonl#L34) | Brier score ↓ | 0.0652169 | [Prior odds](data/answers.jsonl#L34) | 0.0430489 | [3/5](data/measurements.jsonl#L34) |
| [oss-q035](../cases/quality/tabular/oss-q035.md) | [Informative missingness in baseline measurements](data/cases.jsonl#L35) | RMSE ↓ | 63.8147 | [Median plus flags](data/answers.jsonl#L35) | 59.5221 | [5/5](data/measurements.jsonl#L35) |
| [oss-q036](../cases/quality/tabular/oss-q036.md) | [Robust fitting with corrupted targets](data/cases.jsonl#L36) | RMSE ↓ | 85.717 | [Huber loss](data/answers.jsonl#L36) | 59.2628 | [5/5](data/measurements.jsonl#L36) |
| [oss-q037](../cases/quality/tabular/oss-q037.md) | [Forecasting an upper quantile of progression](data/cases.jsonl#L37) | 90th percentile pinball loss ↓ | 22.6348 | [Linear quantile](data/answers.jsonl#L37) | 10.2928 | [4/5](data/measurements.jsonl#L37) |
| [oss-q038](../cases/quality/tabular/oss-q038.md) | [High-cardinality categorical representation](data/cases.jsonl#L38) | ROC AUC ↑ | 0.522561 | [One-hot effects](data/answers.jsonl#L38) | 0.742288 | [4/5](data/measurements.jsonl#L38) |
| [oss-q039](../cases/quality/tabular/oss-q039.md) | [Interacting quality control signals](data/cases.jsonl#L39) | ROC AUC ↑ | 0.517914 | [Cross-products](data/answers.jsonl#L39) | 0.899739 | [5/5](data/measurements.jsonl#L39) |
| [oss-q040](../cases/quality/tabular/oss-q040.md) | [Rare-event alert thresholds](data/cases.jsonl#L40) | F1 ↑ | 0.294253 | [Cross-validated F1](data/answers.jsonl#L40) | 0.417233 | [4/5](data/measurements.jsonl#L40) |
| [oss-q041](../cases/quality/tabular/oss-q041.md) | [Resilience to a missing primary sensor](data/cases.jsonl#L41) | Brier score ↓ | 0.177846 | [Fallback model](data/answers.jsonl#L41) | 0.128516 | [5/5](data/measurements.jsonl#L41) |
| [oss-q042](../cases/quality/tabular/oss-q042.md) | [Unequal observation durations for event rates](data/cases.jsonl#L42) | mean Poisson deviance ↓ | 3.74974 | [Long contracts only](data/answers.jsonl#L42) | 3.6602 | [3/5](data/measurements.jsonl#L42) |
| [oss-q043](../cases/quality/tabular/oss-q043.md) | [Conditional spend with many nonbuyers](data/cases.jsonl#L43) | RMSE ↓ | 4.48078 | [Two-part model](data/answers.jsonl#L43) | 3.99439 | [5/5](data/measurements.jsonl#L43) |
| [oss-q044](../cases/quality/tabular/oss-q044.md) | [Predicting multiplicative repair costs](data/cases.jsonl#L44) | mean absolute error ↓ | 15.7312 | [Geometric prediction](data/answers.jsonl#L44) | 8.66507 | [5/5](data/measurements.jsonl#L44) |
| [oss-q045](../cases/quality/tabular/oss-q045.md) | [Partial pooling across service branches](data/cases.jsonl#L45) | RMSE ↓ | 2.96348 | [Penalized effects](data/answers.jsonl#L45) | 2.64678 | [4/5](data/measurements.jsonl#L45) |
| [oss-q046](../cases/quality/tabular/oss-q046.md) | [Representing circular inputs](data/cases.jsonl#L46) | RMSE ↓ | 2.31902 | [Two harmonics](data/answers.jsonl#L46) | 0.520361 | [5/5](data/measurements.jsonl#L46) |
| [oss-q047](../cases/quality/tabular/oss-q047.md) | [Nonlinear calibration of a saturating sensor](data/cases.jsonl#L47) | RMSE ↓ | 1.55429 | [Isotonic fit](data/answers.jsonl#L47) | 1.04362 | [3/5](data/measurements.jsonl#L47) |
| [oss-q048](../cases/quality/tabular/oss-q048.md) | [Joint modeling of related outputs](data/cases.jsonl#L48) | mean per-output RMSE ↓ | 2.54808 | [Joint sparsity](data/answers.jsonl#L48) | 1.32565 | [4/5](data/measurements.jsonl#L48) |
| [oss-q049](../cases/quality/tabular/oss-q049.md) | [Extrapolation beyond the calibration range](data/cases.jsonl#L49) | RMSE ↓ | 1.33071 | [Global curvature](data/answers.jsonl#L49) | 0.15671 | [5/5](data/measurements.jsonl#L49) |
| [oss-q050](../cases/quality/tabular/oss-q050.md) | [Regression under a changed sensor convention](data/cases.jsonl#L50) | RMSE ↓ | 1.28742 | [Matching site](data/answers.jsonl#L50) | 0.939761 | [4/5](data/measurements.jsonl#L50) |

## Vision and representations

[Experiment code](experiments/vision.py)

| Case | Decision | Metric | Baseline | Winning change | Result | First |
|---|---|---|---:|---|---:|---:|
| [oss-q051](../cases/quality/vision/oss-q051.md) | [handwriting alignment](data/cases.jsonl#L51) | accuracy ↑ | 0.565943 | [Center on intensity mass](data/answers.jsonl#L51) | 0.887034 | [3/3](data/measurements.jsonl#L51) |
| [oss-q052](../cases/quality/vision/oss-q052.md) | [training augmentation for rotated digits](data/cases.jsonl#L52) | accuracy ↑ | 0.820812 | [Rotated views](data/answers.jsonl#L52) | 0.953255 | [3/3](data/measurements.jsonl#L52) |
| [oss-q053](../cases/quality/vision/oss-q053.md) | [prototype selection under a memory cap](data/cases.jsonl#L53) | accuracy ↑ | 0.87813 | [Cluster representatives](data/answers.jsonl#L53) | 0.977184 | [3/3](data/measurements.jsonl#L53) |
| [oss-q054](../cases/quality/vision/oss-q054.md) | [class-conditional digit modeling](data/cases.jsonl#L54) | accuracy ↑ | 0.899277 | [Regularized pooled discriminant](data/answers.jsonl#L54) | 0.948247 | [3/3](data/measurements.jsonl#L54) |
| [oss-q055](../cases/quality/vision/oss-q055.md) | [semi-supervised image classification](data/cases.jsonl#L55) | accuracy ↑ | 0.775737 | [Neighborhood diffusion](data/answers.jsonl#L55) | 0.890373 | [3/3](data/measurements.jsonl#L55) |
| [oss-q056](../cases/quality/vision/oss-q056.md) | [unseen character detection](data/cases.jsonl#L56) | novelty AUROC ↑ | 0.172148 | [Local density ratio](data/answers.jsonl#L56) | 0.955563 | [3/3](data/measurements.jsonl#L56) |
| [oss-q057](../cases/quality/vision/oss-q057.md) | [impulse noise restoration](data/cases.jsonl#L57) | mean squared intensity error ↓ | 0.0691648 | [Selective median](data/answers.jsonl#L57) | 0.0442244 | [3/3](data/measurements.jsonl#L57) |
| [oss-q058](../cases/quality/vision/oss-q058.md) | [denoising with clean reference scans](data/cases.jsonl#L58) | mean squared intensity error ↓ | 0.0374052 | [Reference averaging](data/answers.jsonl#L58) | 0.0158518 | [3/3](data/measurements.jsonl#L58) |
| [oss-q059](../cases/quality/vision/oss-q059.md) | [failed scanner column imputation](data/cases.jsonl#L59) | missing-column MSE ↓ | 0.119156 | [Global conditional prediction](data/answers.jsonl#L59) | 0.0533478 | [3/3](data/measurements.jsonl#L59) |
| [oss-q060](../cases/quality/vision/oss-q060.md) | [blur inversion under sensor noise](data/cases.jsonl#L60) | mean squared intensity error ↓ | 0.0429476 | [Damped inverse](data/answers.jsonl#L60) | 0.0204118 | [3/3](data/measurements.jsonl#L60) |
| [oss-q061](../cases/quality/vision/oss-q061.md) | [single-image resolution enhancement](data/cases.jsonl#L61) | mean squared intensity error ↓ | 0.0497438 | [Learned linear upsampling](data/answers.jsonl#L61) | 0.0211854 | [3/3](data/measurements.jsonl#L61) |
| [oss-q062](../cases/quality/vision/oss-q062.md) | [fixed-width image transform coding](data/cases.jsonl#L62) | mean squared intensity error ↓ | 0.123785 | [Learned principal axes](data/answers.jsonl#L62) | 0.0185179 | [3/3](data/measurements.jsonl#L62) |
| [oss-q063](../cases/quality/vision/oss-q063.md) | [two-bit grayscale coding](data/cases.jsonl#L63) | mean squared intensity error ↓ | 0.00426433 | [Distribution-adapted palette](data/answers.jsonl#L63) | 0.00365612 | [3/3](data/measurements.jsonl#L63) |
| [oss-q064](../cases/quality/vision/oss-q064.md) | [foreground extraction under exposure drift](data/cases.jsonl#L64) | pixel F1 ↑ | 0.85056 | [Midrange threshold](data/answers.jsonl#L64) | 0.970492 | [3/3](data/measurements.jsonl#L64) |
| [oss-q065](../cases/quality/vision/oss-q065.md) | [counting overlapping objects](data/cases.jsonl#L65) | absolute count error ↓ | 3.3125 | [Interior distance peaks](data/answers.jsonl#L65) | 1.63889 | [3/3](data/measurements.jsonl#L65) |
| [oss-q066](../cases/quality/vision/oss-q066.md) | [noisy boundary ranking](data/cases.jsonl#L66) | boundary average precision ↑ | 0.190927 | [Derivative of Gaussian](data/answers.jsonl#L66) | 0.885393 | [3/3](data/measurements.jsonl#L66) |
| [oss-q067](../cases/quality/vision/oss-q067.md) | [periodic texture orientation](data/cases.jsonl#L67) | angular error (degrees) ↓ | 2.47279 | [Smooth before gradients](data/answers.jsonl#L67) | 1.1383 | [3/3](data/measurements.jsonl#L67) |
| [oss-q068](../cases/quality/vision/oss-q068.md) | [bright spot localization](data/cases.jsonl#L68) | localization error (pixels) ↓ | 19.5445 | [Local background rejection](data/answers.jsonl#L68) | 0.511434 | [3/3](data/measurements.jsonl#L68) |
| [oss-q069](../cases/quality/vision/oss-q069.md) | [pairwise image registration](data/cases.jsonl#L69) | displacement error (pixels) ↓ | 1.46985 | [Cross-correlation](data/answers.jsonl#L69) | 0.00694444 | [3/3](data/measurements.jsonl#L69) |
| [oss-q070](../cases/quality/vision/oss-q070.md) | [periodic interference removal](data/cases.jsonl#L70) | pixel MSE ↓ | 0.02 | [Frequency notch](data/answers.jsonl#L70) | 4.05e-07 | [3/3](data/measurements.jsonl#L70) |
| [oss-q071](../cases/quality/vision/oss-q071.md) | [blind separation of three image layers](data/cases.jsonl#L71) | matched absolute correlation ↑ | 0.701662 | [Independent components](data/answers.jsonl#L71) | 0.992374 | [3/3](data/measurements.jsonl#L71) |
| [oss-q072](../cases/quality/embeddings/oss-q072.md) | [nonconvex embedding clusters](data/cases.jsonl#L72) | adjusted Rand index ↑ | 0.239855 | [Graph partition](data/answers.jsonl#L72) | 0.907273 | [3/3](data/measurements.jsonl#L72) |
| [oss-q073](../cases/quality/embeddings/oss-q073.md) | [heterogeneous cluster geometry](data/cases.jsonl#L73) | adjusted Rand index ↑ | 0.447131 | [Component covariance mixture](data/answers.jsonl#L73) | 0.872124 | [3/3](data/measurements.jsonl#L73) |
| [oss-q074](../cases/quality/embeddings/oss-q074.md) | [spectral clustering by material signature](data/cases.jsonl#L74) | adjusted Rand index ↑ | 0.0468345 | [Normalize observations](data/answers.jsonl#L74) | 0.953942 | [3/3](data/measurements.jsonl#L74) |
| [oss-q075](../cases/quality/embeddings/oss-q075.md) | [unsupervised group count selection](data/cases.jsonl#L75) | absolute cluster count error ↓ | 1.38889 | [Mean silhouette](data/answers.jsonl#L75) | 0 | [3/3](data/measurements.jsonl#L75) |
| [oss-q076](../cases/quality/embeddings/oss-q076.md) | [cross-encoder feature alignment](data/cases.jsonl#L76) | coordinate MSE ↓ | 2.329 | [Orthogonal fit](data/answers.jsonl#L76) | 0.140534 | [3/3](data/measurements.jsonl#L76) |
| [oss-q077](../cases/quality/embeddings/oss-q077.md) | [two-dimensional embedding visualization](data/cases.jsonl#L77) | trustworthiness at 10 ↑ | 0.669501 | [Geodesic chart](data/answers.jsonl#L77) | 0.875063 | [3/3](data/measurements.jsonl#L77) |

## Code language models and tooling

[Experiment code](experiments/code.py)

| Case | Decision | Metric | Baseline | Winning change | Result | First |
|---|---|---|---:|---|---:|---:|
| [oss-q078](../cases/quality/code/oss-q078.md) | [Code language model context](data/cases.jsonl#L78) | bits per byte ↓ | 3.61091 | [Interpolated orders](data/answers.jsonl#L78) | 2.26116 | [3/3](data/measurements.jsonl#L78) |
| [oss-q079](../cases/quality/code/oss-q079.md) | [Online source compression](data/cases.jsonl#L79) | bits per byte ↓ | 2.71787 | [File-level adaptation](data/answers.jsonl#L79) | 2.39506 | [3/3](data/measurements.jsonl#L79) |
| [oss-q080](../cases/quality/code/oss-q080.md) | [Punctuation recovery](data/cases.jsonl#L80) | accuracy ↑ | 0.671591 | [Joint context](data/answers.jsonl#L80) | 0.71344 | [3/3](data/measurements.jsonl#L80) |
| [oss-q081](../cases/quality/code/oss-q081.md) | [Python call prediction](data/cases.jsonl#L81) | accuracy ↑ | 0.948085 | [Previous-token context](data/answers.jsonl#L81) | 0.961244 | [3/3](data/measurements.jsonl#L81) |
| [oss-q082](../cases/quality/code/oss-q082.md) | [Identifier word boundaries](data/cases.jsonl#L82) | accuracy ↑ | 0.947964 | [Four-letter window](data/answers.jsonl#L82) | 0.971128 | [2/3](data/measurements.jsonl#L82) |
| [oss-q083](../cases/quality/code/oss-q083.md) | [Relative indentation](data/cases.jsonl#L83) | accuracy ↑ | 0.543249 | [Boundary characters](data/answers.jsonl#L83) | 0.888819 | [3/3](data/measurements.jsonl#L83) |
| [oss-q084](../cases/quality/code/oss-q084.md) | [Identifier completion](data/cases.jsonl#L84) | accuracy ↑ | 0.437852 | [Recency cache](data/answers.jsonl#L84) | 0.649676 | [3/3](data/measurements.jsonl#L84) |
| [oss-q085](../cases/quality/code/oss-q085.md) | [Ambiguous deletion repair](data/cases.jsonl#L85) | accuracy ↑ | 0.411148 | [Local preference](data/answers.jsonl#L85) | 0.839892 | [3/3](data/measurements.jsonl#L85) |
| [oss-q086](../cases/quality/code/oss-q086.md) | [Source package identification](data/cases.jsonl#L86) | macro F1 ↑ | 0.628945 | [Character shingles](data/answers.jsonl#L86) | 0.655783 | [3/3](data/measurements.jsonl#L86) |
| [oss-q087](../cases/quality/code/oss-q087.md) | [Comment fragment classification](data/cases.jsonl#L87) | macro F1 ↑ | 0.469379 | [Syntax density](data/answers.jsonl#L87) | 0.828793 | [3/3](data/measurements.jsonl#L87) |

## CPU time

[Experiment code](experiments/runtime.py)

| Case | Decision | Metric | Baseline | Winning change | Result | First |
|---|---|---|---:|---|---:|---:|
| [oss-p001](../cases/perf/runtime/oss-p001.md) | [Dense search scoring](data/cases.jsonl#L88) | µs per call ↓ | 26622.4 | [Batch GEMM](data/answers.jsonl#L88) | 471.907 | [9/9](data/measurements.jsonl#L88) |
| [oss-p002](../cases/perf/runtime/oss-p002.md) | [Retrieval top-k](data/cases.jsonl#L89) | µs per call ↓ | 1391.11 | [Partial selection](data/answers.jsonl#L89) | 104.356 | [9/9](data/measurements.jsonl#L89) |
| [oss-p003](../cases/perf/runtime/oss-p003.md) | [Sparse gradient accumulation](data/cases.jsonl#L90) | µs per call ↓ | 21143.3 | [Weighted histogram](data/answers.jsonl#L90) | 120.342 | [9/9](data/measurements.jsonl#L90) |
| [oss-p004](../cases/perf/runtime/oss-p004.md) | [Time-series features](data/cases.jsonl#L91) | µs per call ↓ | 3017.17 | [Running prefix differences](data/answers.jsonl#L91) | 223.391 | [9/9](data/measurements.jsonl#L91) |
| [oss-p005](../cases/perf/runtime/oss-p005.md) | [Decision tree inference](data/cases.jsonl#L92) | µs per call ↓ | 9795.72 | [Full batch](data/answers.jsonl#L92) | 57.8483 | [9/9](data/measurements.jsonl#L92) |
| [oss-p006](../cases/perf/runtime/oss-p006.md) | [Pairwise embedding distances](data/cases.jsonl#L93) | µs per call ↓ | 8340.15 | [Gram expansion](data/answers.jsonl#L93) | 377.506 | [9/9](data/measurements.jsonl#L93) |
| [oss-p007](../cases/perf/runtime/oss-p007.md) | [Calibration curve counts](data/cases.jsonl#L94) | µs per call ↓ | 5815.05 | [Sorted lookup](data/answers.jsonl#L94) | 591.88 | [9/9](data/measurements.jsonl#L94) |
| [oss-p008](../cases/perf/runtime/oss-p008.md) | [Whitening transform](data/cases.jsonl#L95) | µs per call ↓ | 3580.23 | [Precompute inverse](data/answers.jsonl#L95) | 24.9202 | [9/9](data/measurements.jsonl#L95) |
| [oss-p009](../cases/perf/runtime/oss-p009.md) | [Categorical projection](data/cases.jsonl#L96) | µs per call ↓ | 2795.09 | [Indexed read](data/answers.jsonl#L96) | 30.8033 | [9/9](data/measurements.jsonl#L96) |
| [oss-p010](../cases/perf/runtime/oss-p010.md) | [Image smoothing](data/cases.jsonl#L97) | µs per call ↓ | 7210.32 | [Separable uniform filters](data/answers.jsonl#L97) | 186.981 | [9/9](data/measurements.jsonl#L97) |
| [oss-p011](../cases/perf/runtime/oss-p011.md) | [Frozen normalization in a linear head](data/cases.jsonl#L98) | µs per call ↓ | 504.613 | [Fold into weights](data/answers.jsonl#L98) | 393.536 | [9/9](data/measurements.jsonl#L98) |
| [oss-p012](../cases/perf/runtime/oss-p012.md) | [Class probability normalization](data/cases.jsonl#L99) | µs per call ↓ | 7099.3 | [Full scratch buffer](data/answers.jsonl#L99) | 1091.53 | [8/9](data/measurements.jsonl#L99) |

## Storage

[Experiment code](experiments/storage.py)

| Case | Decision | Metric | Baseline | Winning change | Result | First |
|---|---|---|---:|---|---:|---:|
| [oss-p013](../cases/perf/storage/oss-p013.md) | [Lexical index memory](data/cases.jsonl#L100) | payload bytes ↓ | 84280 | [Compressed rows](data/answers.jsonl#L100) | 8142.67 | [3/3](data/measurements.jsonl#L100) |
| [oss-p014](../cases/perf/storage/oss-p014.md) | [Image mask storage](data/cases.jsonl#L101) | payload bytes ↓ | 38336 | [Bit array](data/answers.jsonl#L101) | 4792 | [3/3](data/measurements.jsonl#L101) |
| [oss-p015](../cases/perf/storage/oss-p015.md) | [Training image representation](data/cases.jsonl#L102) | payload bytes ↓ | 306688 | [Integer intensities](data/answers.jsonl#L102) | 38336 | [3/3](data/measurements.jsonl#L102) |
| [oss-p016](../cases/perf/storage/oss-p016.md) | [Vocabulary serialization](data/cases.jsonl#L103) | payload bytes ↓ | 4571.33 | [Front coding](data/answers.jsonl#L103) | 1961.33 | [3/3](data/measurements.jsonl#L103) |
| [oss-p017](../cases/perf/storage/oss-p017.md) | [Experiment log compression](data/cases.jsonl#L104) | payload bytes ↓ | 660185 | [Whole-shard framing](data/answers.jsonl#L104) | 50591.3 | [3/3](data/measurements.jsonl#L104) |
| [oss-p018](../cases/perf/storage/oss-p018.md) | [Dense vector compression](data/cases.jsonl#L105) | payload bytes ↓ | 174592 | [Byte shuffle](data/answers.jsonl#L105) | 149377 | [3/3](data/measurements.jsonl#L105) |
| [oss-p019](../cases/perf/storage/oss-p019.md) | [Sequence batch memory](data/cases.jsonl#L106) | payload bytes ↓ | 6777.33 | [Sorted batches](data/answers.jsonl#L106) | 4882.67 | [3/3](data/measurements.jsonl#L106) |
