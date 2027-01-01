# Ada on MLE-bench Lite

Ada earned a medal on **6 of 22 competitions (27.27%)**, up from **3 of 22 (13.64%)** for the initial designs. The increase was **13.64 percentage points** using unrounded rates. This was one CPU run with capped training data and a task-specific [Ada adapter](ada.py).

| OpenAI grader | Initial design | Ada after search |
|---|---:|---:|
| Valid submissions | 22/22 | 22/22 |
| Above median | 5/22 | 8/22 |
| Gold / silver / bronze | 1 / 2 / 0 | 1 / 4 / 1 |
| Any medal | 3/22 | 6/22 |

Ada improved the validation score on all 22 tasks. On held-out data, **20 scores improved and two regressed**. Three improvements crossed a medal threshold, for leaf species, bird calls and whale calls. On the binary medal measure that gives three wins, 19 ties and zero losses.

- **Whale calls** improved from 0.85893 to 0.96201 AUC. Ada replaced ridge regression on the full spectrum with an ensemble of randomized trees on short time windows in the low-frequency band.
- **Catheter placement** fell from 0.67495 to 0.65479 AUC. Adding texture and color features and switching to trees improved validation AUC from 0.68263 to 0.74759. That gain did not transfer to the test set.
- **Transparent conductors** worsened from 0.06061 to 0.06102 mean RMSLE when Ada increased boosting rounds from 55 to 100 and leaves from 7 to 15. Both models earned silver.

Three competitions also appear in [Instinct's Research Proposals](README.md#check-for-development-overlap). Excluding NYC taxi fares, Spooky Author and Tabular May 2022 leaves **17 improvements and two regressions**. All six Ada medals and all three initial medals remain.

## Competition scores

[Download all 44 grades as CSV](ada-results.csv). Arrows indicate the better direction. A dagger (†) marks an above-median score without a medal. QWK means quadratic weighted kappa. Trial 1 is the initial design. The change column compares the underlying metric within that competition.

| Competition | Metric | Initial | Ada | Change | Selected trial |
|---|---|---:|---:|---|---:|
| Cactus | AUC ↑ | 0.93472 | 0.98457 | Win | 5 |
| Retinopathy | QWK ↑ | 0.55573 | 0.66809 | Win | 4 |
| Document denoising | RMSE ↓ | 0.02455 silver | 0.02111 silver | Win | 5 |
| Insult detection | AUC ↑ | 0.87874 gold | 0.90850 gold | Win | 2 |
| Dog breeds | Log loss ↓ | 4.61389 | 4.57602 | Win | 8 |
| Dogs vs. cats | Log loss ↓ | 0.65337 | 0.62056 | Win | 5 |
| Histopathology | AUC ↑ | 0.77823 | 0.89709 | Win | 4 |
| Toxic comments | Mean AUC ↑ | 0.95591 | 0.97158 | Win | 4 |
| Leaf species | Log loss ↓ | 0.12444 | 0.01337 bronze | Win | 3 |
| Bird calls | AUC ↑ | 0.86988 † | 0.90443 silver | Win | 6 |
| NYC taxi fares | RMSE ↓ | 5.62958 | 4.65310 | Win | 3 |
| Transparent conductors | Mean RMSLE ↓ | 0.06061 silver | 0.06102 silver | Loss | 5 |
| Plant pathology | Mean AUC ↑ | 0.63622 | 0.70642 | Win | 3 |
| Pizza requests | AUC ↑ | 0.57639 | 0.59689 | Win | 6 |
| Catheter placement | AUC ↑ | 0.67495 | 0.65479 | Loss | 4 |
| Melanoma | AUC ↑ | 0.67169 | 0.67460 | Win | 8 |
| Spooky author | Log loss ↓ | 0.41515 † | 0.37167 † | Win | 7 |
| Tabular Dec 2021 | Accuracy ↑ | 0.93861 | 0.95485 † | Win | 3 |
| Tabular May 2022 | AUC ↑ | 0.81970 | 0.95273 | Win | 3 |
| English normalization | Accuracy ↑ | 0.96103 | 0.97158 | Win | 2 |
| Russian normalization | Accuracy ↑ | 0.90923 | 0.93538 | Win | 2 |
| Whale calls | AUC ↑ | 0.85893 | 0.96201 silver | Win | 3 |

## How we ran the test

We ran the [CPU adapter](ada.py) once per competition, using seed 2026. The [original Ada policy](../../examples/researchers/policies/ada_grid.py) ranked edits using the validation history. The adapter provided the feature choices, models, initial preferences and training code. We used no language model, external memory, GPU or pretrained weights.

1. Start with the last option on each axis. Score that design on a fixed validation split of the public training data.
2. Ask Ada for seven more designs, feeding back validation loss after each trial. Choose the lowest loss, breaking ties in favor of the earliest trial.
3. Refit the selected design and the initial design separately on the same training pool. Freeze both sets of predictions for every competition before grading.
4. Use the [OpenAI grader at 3f3a50b](https://github.com/openai/mle-bench/tree/3f3a50b15ed3a7362562dd3153bae373dde8f4d5) locally. Compare each score in the direction specified by the grader. Count medals and above-median scores against the corresponding competition leaderboard.

This measures the value of adding the entire search procedure to one starting design. The starting design has no proposal budget. A comparison of two search policies would need equal budgets and repeated runs. One run provides no estimate of seed variability. The scores are separate from Instinct's architecture results.

## Reproduction and data checks

Follow [Run Ada on CPU](README.md#run-ada-on-cpu) with all competitions, one repeat and the default seed. We used Python 3.12, NumPy 2.3.5, pandas 2.3.3, scikit-learn 1.8.0, SciPy 1.17.0 and Pillow 13.0.0. Each training process used one compute thread. The processes shared four CPU cores and 16 GiB of RAM. See the [training limits](README.md#run-ada-on-cpu) for each adapter.

We used [TIGER-Lab's prepared data](https://huggingface.co/datasets/TIGER-Lab/mle-bench/tree/9bd0d2d69793f68a57e7b148fd007898a0987abf) and OpenAI's preparation code with public copies of [Jigsaw](https://huggingface.co/datasets/thesofakillers/jigsaw-toxic-comment-classification-challenge), [Spooky Author](https://huggingface.co/datasets/hkadxqq/spooky-author-identification) and [NoisyOffice](https://archive.ics.uci.edu/dataset/318/noisyoffice). We removed merge markers from the four APTOS CSVs and checked the restored files before training.

All 26 private files matched OpenAI's published checksums. Of 49 public files with published checksums, 48 matched. We streamed only the first 50,000 training rows of the taxi file, so its full-file checksum could not be verified. The two text normalization tasks have no upstream public checksums. These checks cover the files named in the upstream manifests. They do not certify every image or audio clip.

### Image training subsets

Running with all prepared training images changes four training pools. For the same pools, take the first N nonempty image entries in ZIP directory order from the pinned prepared archive under `data/<competition>/prepared/public/train/` (`train_images/` for APTOS). Use a separate data directory and keep **all test images**. The adapter samples up to 5,000 of the available training images with the run seed.

| Training pool | N | SHA-256 of sorted filenames |
|---|---:|---|
| APTOS | 350 | `72550977caf3429de00beeaf335f07c1448860a1151d4c49eea0e12caae19173` |
| Dogs vs. cats | 5,200 | `b0460a7a351bdfdc398110c0d3608bcb397ab4bffd0f36bc9f094efdcf79dfe8` |
| Histopathology | 5,000 | `68035e1c92ae3abc7867e9772d81b5ff1467538b4297f6bc9307042e043147b3` |
| RANZCR | 1,500 | `f19d6ad5e1869ed0897fd0e86488d59e8ce41f96a1de7754860d2bcc8576f54a` |

To verify a pool before sampling, hash the UTF-8 bytes of the sorted image basenames joined with a single newline, with no trailing newline. Obtain data under the relevant competition terms. This integration includes no competition data or predictions.

### Training diagnostics

Some Jigsaw classifiers reached the 15-iteration limit before convergence. We kept that limit fixed. The bird recordings issued a WAV header warning. All 322 files contained the declared 160,000 audio samples, although their outer headers overstated the file length by eight bytes. We restarted the whale task before grading to handle short recordings with fewer than eight spectral frames.
