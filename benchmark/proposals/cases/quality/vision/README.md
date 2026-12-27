# Quality · Computer vision

[All cases](../../README.md) › [Quality](../README.md) · 28 cases

| Case ID | Question | Metric |
|---|---|---|
| `q17-detector-few-labels` | [How can a waste detector improve when only 5% of images have box labels?](q17-detector-few-labels.md) | mAP50-95 |
| `q40-plants-in-plot-photos` | [How can single-plant training photos help identify every species in a plot?](q40-plants-in-plot-photos.md) | private macro-F1 |
| `q42-knee-mri-report-labels` | [How should a knee MRI classifier learn with 58 expert reads reserved for validation?](q42-knee-mri-report-labels.md) | out-of-fold mean ROC AUC |
| `q43-tree-species-from-bark` | [How can a model identify tree species more accurately from bark photos?](q43-tree-species-from-bark.md) | photo-level accuracy (%) |
| `q45-xray-rare-findings` | [How can a chest X-ray classifier detect rare findings more reliably?](q45-xray-rare-findings.md) | mAP |
| `q49-solar-filaments` | [What improves detection and segmentation of solar filaments in telescope images?](q49-solar-filaments.md) | panoptic quality |
| `q50-drone-small-objects` | [How can a small detector find tiny vehicles and people in drone photos?](q50-drone-small-objects.md) | AP on test-dev |
| `oss-q051` | [How can a digit reader handle one-pixel shifts in scanned handwriting?](oss-q051.md) | accuracy |
| `oss-q052` | [Which training views help a digit reader recognize tilted handwriting?](oss-q052.md) | accuracy |
| `oss-q053` | [How should a handwriting reader choose just six templates per digit?](oss-q053.md) | accuracy |
| `oss-q054` | [How should a digit classifier account for variation in nearby pixels?](oss-q054.md) | accuracy |
| `oss-q055` | [How can unlabeled scans help a reader with three labeled samples per digit?](oss-q055.md) | accuracy |
| `oss-q056` | [How can a scanner detect a digit missing from its training set?](oss-q056.md) | novelty AUROC |
| `oss-q057` | [How can a scanner remove salt-and-pepper noise without losing thin strokes?](oss-q057.md) | mean squared intensity error |
| `oss-q058` | [How can a scanner reduce Gaussian noise in low-resolution glyphs?](oss-q058.md) | mean squared intensity error |
| `oss-q059` | [How can a scanner reconstruct a failed column in an 8×8 digit image?](oss-q059.md) | missing-column MSE |
| `oss-q060` | [How can a decoder undo known optical blur in noisy glyph images?](oss-q060.md) | mean squared intensity error |
| `oss-q061` | [How can a decoder reconstruct an 8×8 digit from a 4×4 thumbnail?](oss-q061.md) | mean squared intensity error |
| `oss-q062` | [Which ten coefficients best preserve a handwritten digit image?](oss-q062.md) | mean squared intensity error |
| `oss-q063` | [Which four gray levels minimize pixel error in digit images?](oss-q063.md) | mean squared intensity error |
| `oss-q064` | [How should a scanner separate ink from background as exposure changes?](oss-q064.md) | pixel F1 |
| `oss-q065` | [How can an image counter distinguish overlapping bright spots?](oss-q065.md) | absolute count error |
| `oss-q066` | [Which edge detector best locates circular boundaries in noisy images?](oss-q066.md) | boundary average precision |
| `oss-q067` | [How can a camera estimate the orientation of a noisy fabric pattern?](oss-q067.md) | angular error (degrees) |
| `oss-q068` | [How can an imager locate a bright spot against uneven illumination?](oss-q068.md) | localization error (pixels) |
| `oss-q069` | [How can a camera measure the shift between two noisy views of a disk?](oss-q069.md) | displacement error (pixels) |
| `oss-q070` | [How can a sensor remove horizontal bands that repeat every four rows?](oss-q070.md) | pixel MSE |
| `oss-q071` | [How can three mixed sensor channels reveal three independent image layers?](oss-q071.md) | matched absolute correlation |
