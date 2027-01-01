# Extracted experimental memory on 56 architecture problems

[Method and replay](README.md) · [Frozen plan](plan.md) · [New responses](decisions.json) · [Original controls](../results/README.md)

Each row covers 56 targets and three draws of GPT-6.3 Astra at maximum reasoning. Each target allows two probes. Cold and raw replay the original sessions. Rules summarizes the same eight earlier populations into three conditional rules. Reflection applies these to the current drafts. Ranked reconsiders only the second experiment. It inherits the first experiment, forecasts and independent selection from Reflection.

Transfer and retry are direction accuracies. A practical hit requires a design within the margin of the best on both private workloads. Lower regret is better. The main comparison is allocation regret saved by ranking relative to reflection.

## Primary panel

| Researcher | Transfer | Retry | Allocation hit | Final selection hit | Allocation regret ↓ | Selection regret ↓ |
|---|---:|---:|---:|---:|---:|---:|
| cold | 73.8% | 82.7% | 56.0% | 67.9% | 7.66 | 3.36 |
| raw | 84.5% | 91.1% | 67.3% | 74.4% | 5.53 | 2.43 |
| rules | 81.5% | 91.1% | 72.0% | 76.2% | 4.45 | 2.52 |
| reflection | 81.0% | 91.1% | 70.2% | 73.8% | 4.89 | 2.60 |
| ranked | 81.0% | 91.1% | 70.2% | 73.8% | 4.38 | 2.60 |

The reversal checks require both directions of a matched change to be correct. Available counts decisions with at least one practical hit among the starter and the tested designs. Passed over counts those where a different design was chosen and missed.

| Policy | Both transfer directions | Both retry directions | Harmful retries | Missed useful retries | Available after 2 | Kept | Passed over |
|---|---:|---:|---:|---:|---:|---:|---:|
| cold | 46.1% | 67.3% | 8.3% | 26.2% | 121/168 | 94/168 | 27 |
| raw | 69.1% | 82.7% | 8.3% | 9.5% | 139/168 | 113/168 | 26 |
| rules | 63.6% | 83.9% | 7.1% | 10.7% | 143/168 | 121/168 | 22 |
| reflection | 62.4% | 83.9% | 7.1% | 10.7% | 137/168 | 118/168 | 19 |
| ranked | 62.4% | 83.9% | 7.1% | 10.7% | 137/168 | 118/168 | 19 |

### Allocation by family

The first five columns after family are practical hits. The last four give mean regret points saved. A positive number favors the first policy in the column heading. Each family has only two streams.

| Family | Cold hits | Raw hits | Rules hits | Reflection hits | Ranked hits | Rules vs raw | Reflection vs raw | Ranked vs raw | Ranked vs reflection |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dnn | 16/24 | 22/24 | 22/24 | 23/24 | 23/24 | +1.47 | +2.10 | +3.11 | +1.01 |
| gr | 8/24 | 14/24 | 17/24 | 17/24 | 17/24 | +3.78 | +4.38 | +4.38 | +0.00 |
| sets | 20/24 | 21/24 | 20/24 | 19/24 | 19/24 | +0.11 | -0.07 | -0.07 | +0.00 |
| slm | 17/24 | 19/24 | 20/24 | 18/24 | 17/24 | +2.35 | +0.43 | +0.36 | -0.06 |
| tabular | 10/24 | 9/24 | 12/24 | 12/24 | 12/24 | +3.96 | +3.96 | +4.54 | +0.58 |
| temporal | 12/24 | 20/24 | 19/24 | 18/24 | 19/24 | -0.21 | -1.88 | -0.51 | +1.37 |
| vision | 11/24 | 8/24 | 11/24 | 11/24 | 11/24 | -3.85 | -4.43 | -3.75 | +0.67 |
| All | 94/168 | 113/168 | 121/168 | 118/168 | 118/168 | +1.09 | +0.64 | +1.15 | +0.51 |

### Paired estimates

Wins and losses use mean regret within a target across three draws. Intervals resample all four targets in a stream together, with 5,000 draws of 14 streams. These are exploratory intervals without a multiplicity correction.

| Policy vs reference | Allocation saved | 95% interval | Better / tied / worse targets | Selection saved | 95% interval |
|---|---:|---:|---:|---:|---:|
| raw vs cold | +2.13 | -0.86 to +5.36 | 20 / 28 / 8 | +0.93 | +0.28 to +1.59 |
| rules vs cold | +3.21 | +1.09 to +5.58 | 20 / 30 / 6 | +0.83 | -0.13 to +1.72 |
| reflection vs cold | +2.77 | +0.67 to +5.19 | 21 / 28 / 7 | +0.75 | +0.11 to +1.50 |
| ranked vs cold | +3.28 | +1.46 to +5.38 | 22 / 29 / 5 | +0.75 | +0.11 to +1.50 |
| rules vs raw | +1.09 | -0.84 to +2.96 | 12 / 37 / 7 | -0.09 | -0.82 to +0.63 |
| reflection vs raw | +0.64 | -1.45 to +2.77 | 11 / 36 / 9 | -0.17 | -0.81 to +0.47 |
| ranked vs raw | +1.15 | -0.92 to +3.47 | 11 / 36 / 9 | -0.17 | -0.81 to +0.47 |
| reflection vs rules | -0.44 | -1.49 to +0.42 | 5 / 44 / 7 | -0.08 | -0.64 to +0.51 |
| ranked vs reflection | +0.51 | -0.16 to +1.24 | 4 / 50 / 2 | +0.00 | +0.00 to +0.00 |

### What the reviewer changed

Repeat means the reviewer switched to another measurement of the first design. Alternative means it switched to an edit proposed from memory. Unchanged second experiments retain their original lock. The reviewer selects among tested designs if the second experiment changes.

| Second experiment | Decisions | New hits | Lost hits | Lower / equal / higher regret | Points saved per decision |
|---|---:|---:|---:|---:|---:|
| kept | 140 | 0 | 0 | 0 / 140 / 0 | +0.00 |
| repeat | 18 | 0 | 2 | 1 / 15 / 2 | +1.00 |
| alternative | 10 | 2 | 0 | 4 / 5 / 1 | +6.77 |
| all | 168 | 2 | 2 | 5 / 160 / 3 | +0.51 |

### Individual draws

| Condition | Draw | Transfer | Retry | Allocation | Selection | Allocation regret ↓ | Selection regret ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| cold | 1 | 41/56 | 46/56 | 30/56 | 38/56 | 7.21 | 3.36 |
| cold | 2 | 43/56 | 47/56 | 35/56 | 38/56 | 5.78 | 3.39 |
| cold | 3 | 40/56 | 46/56 | 29/56 | 38/56 | 9.99 | 3.32 |
| raw | 1 | 48/56 | 51/56 | 36/56 | 43/56 | 6.17 | 2.15 |
| raw | 2 | 46/56 | 51/56 | 39/56 | 42/56 | 5.99 | 2.35 |
| raw | 3 | 48/56 | 51/56 | 38/56 | 40/56 | 4.45 | 2.79 |
| rules | 1 | 45/56 | 51/56 | 40/56 | 42/56 | 4.40 | 2.88 |
| rules | 2 | 46/56 | 51/56 | 40/56 | 43/56 | 4.43 | 2.25 |
| rules | 3 | 46/56 | 51/56 | 41/56 | 43/56 | 4.50 | 2.44 |
| reflection | 1 | 44/56 | 51/56 | 38/56 | 39/56 | 4.95 | 2.86 |
| reflection | 2 | 46/56 | 51/56 | 41/56 | 42/56 | 4.24 | 2.59 |
| reflection | 3 | 46/56 | 51/56 | 39/56 | 43/56 | 5.48 | 2.36 |
| ranked | 1 | 44/56 | 51/56 | 40/56 | 39/56 | 3.29 | 2.86 |
| ranked | 2 | 46/56 | 51/56 | 41/56 | 42/56 | 4.24 | 2.59 |
| ranked | 3 | 46/56 | 51/56 | 37/56 | 43/56 | 5.60 | 2.36 |

## Fresh private refits

| Researcher | Transfer | Retry | Allocation hit | Final selection hit | Allocation regret ↓ | Selection regret ↓ |
|---|---:|---:|---:|---:|---:|---:|
| cold | 73.8% | 82.7% | 59.5% | 67.9% | 7.49 | 3.18 |
| raw | 84.5% | 91.1% | 70.2% | 76.2% | 5.89 | 2.25 |
| rules | 81.5% | 91.1% | 73.8% | 76.2% | 4.60 | 2.34 |
| reflection | 81.0% | 91.1% | 72.0% | 73.8% | 5.02 | 2.34 |
| ranked | 81.0% | 91.1% | 72.6% | 73.8% | 4.47 | 2.34 |

The reversal checks require both directions of a matched change to be correct. Available counts decisions with at least one practical hit among the starter and the tested designs. Passed over counts those where a different design was chosen and missed.

| Policy | Both transfer directions | Both retry directions | Harmful retries | Missed useful retries | Available after 2 | Kept | Passed over |
|---|---:|---:|---:|---:|---:|---:|---:|
| cold | 46.1% | 67.3% | 8.3% | 26.2% | 125/168 | 100/168 | 25 |
| raw | 69.1% | 82.7% | 8.3% | 9.5% | 142/168 | 118/168 | 24 |
| rules | 63.6% | 83.9% | 7.1% | 10.7% | 146/168 | 124/168 | 22 |
| reflection | 62.4% | 83.9% | 7.1% | 10.7% | 140/168 | 121/168 | 19 |
| ranked | 62.4% | 83.9% | 7.1% | 10.7% | 140/168 | 122/168 | 18 |

### Allocation by family

The first five columns after family are practical hits. The last four give mean regret points saved. A positive number favors the first policy in the column heading. Each family has only two streams.

| Family | Cold hits | Raw hits | Rules hits | Reflection hits | Ranked hits | Rules vs raw | Reflection vs raw | Ranked vs raw | Ranked vs reflection |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dnn | 16/24 | 22/24 | 22/24 | 23/24 | 23/24 | +2.07 | +2.59 | +4.21 | +1.62 |
| gr | 11/24 | 16/24 | 17/24 | 17/24 | 17/24 | +3.66 | +4.38 | +4.38 | +0.00 |
| sets | 20/24 | 21/24 | 20/24 | 19/24 | 19/24 | +0.11 | -0.06 | -0.06 | +0.00 |
| slm | 17/24 | 19/24 | 20/24 | 18/24 | 18/24 | +2.18 | +0.59 | +0.55 | -0.03 |
| tabular | 13/24 | 12/24 | 15/24 | 15/24 | 15/24 | +4.46 | +4.46 | +4.74 | +0.28 |
| temporal | 12/24 | 20/24 | 19/24 | 18/24 | 19/24 | -0.11 | -1.82 | -0.44 | +1.39 |
| vision | 11/24 | 8/24 | 11/24 | 11/24 | 11/24 | -3.32 | -4.04 | -3.46 | +0.58 |
| All | 100/168 | 118/168 | 124/168 | 121/168 | 122/168 | +1.29 | +0.87 | +1.42 | +0.55 |

### Paired estimates

Wins and losses use mean regret within a target across three draws. Intervals resample all four targets in a stream together, with 5,000 draws of 14 streams. These are exploratory intervals without a multiplicity correction.

| Policy vs reference | Allocation saved | 95% interval | Better / tied / worse targets | Selection saved | 95% interval |
|---|---:|---:|---:|---:|---:|
| raw vs cold | +1.60 | -1.58 to +4.93 | 19 / 28 / 9 | +0.92 | +0.22 to +1.65 |
| rules vs cold | +2.89 | +0.66 to +5.37 | 20 / 30 / 6 | +0.83 | -0.12 to +1.71 |
| reflection vs cold | +2.47 | +0.28 to +4.99 | 21 / 28 / 7 | +0.83 | +0.25 to +1.53 |
| ranked vs cold | +3.02 | +1.19 to +5.12 | 22 / 29 / 5 | +0.83 | +0.25 to +1.53 |
| rules vs raw | +1.29 | -0.51 to +3.08 | 12 / 37 / 7 | -0.09 | -0.88 to +0.67 |
| reflection vs raw | +0.87 | -1.14 to +2.99 | 11 / 36 / 9 | -0.09 | -0.78 to +0.58 |
| ranked vs raw | +1.42 | -0.64 to +3.85 | 11 / 36 / 9 | -0.09 | -0.78 to +0.58 |
| reflection vs rules | -0.42 | -1.40 to +0.41 | 5 / 44 / 7 | +0.00 | -0.50 to +0.60 |
| ranked vs reflection | +0.55 | -0.25 to +1.36 | 4 / 50 / 2 | +0.00 | +0.00 to +0.00 |

### What the reviewer changed

Repeat means the reviewer switched to another measurement of the first design. Alternative means it switched to an edit proposed from memory. Unchanged second experiments retain their original lock. The reviewer selects among tested designs if the second experiment changes.

| Second experiment | Decisions | New hits | Lost hits | Lower / equal / higher regret | Points saved per decision |
|---|---:|---:|---:|---:|---:|
| kept | 140 | 0 | 0 | 0 / 140 / 0 | +0.00 |
| repeat | 18 | 0 | 1 | 1 / 15 / 2 | +1.91 |
| alternative | 10 | 2 | 0 | 4 / 5 / 1 | +5.75 |
| all | 168 | 2 | 1 | 5 / 160 / 3 | +0.55 |

### Individual draws

| Condition | Draw | Transfer | Retry | Allocation | Selection | Allocation regret ↓ | Selection regret ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| cold | 1 | 41/56 | 46/56 | 32/56 | 38/56 | 6.95 | 3.17 |
| cold | 2 | 43/56 | 47/56 | 37/56 | 38/56 | 5.59 | 3.24 |
| cold | 3 | 40/56 | 46/56 | 31/56 | 38/56 | 9.93 | 3.12 |
| raw | 1 | 48/56 | 51/56 | 38/56 | 44/56 | 6.60 | 2.03 |
| raw | 2 | 46/56 | 51/56 | 40/56 | 43/56 | 6.54 | 2.20 |
| raw | 3 | 48/56 | 51/56 | 40/56 | 41/56 | 4.53 | 2.53 |
| rules | 1 | 45/56 | 51/56 | 41/56 | 42/56 | 4.60 | 2.65 |
| rules | 2 | 46/56 | 51/56 | 41/56 | 43/56 | 4.67 | 2.11 |
| rules | 3 | 46/56 | 51/56 | 42/56 | 43/56 | 4.53 | 2.27 |
| reflection | 1 | 44/56 | 51/56 | 39/56 | 39/56 | 4.99 | 2.52 |
| reflection | 2 | 46/56 | 51/56 | 42/56 | 42/56 | 4.26 | 2.41 |
| reflection | 3 | 46/56 | 51/56 | 40/56 | 43/56 | 5.81 | 2.11 |
| ranked | 1 | 44/56 | 51/56 | 41/56 | 39/56 | 3.40 | 2.52 |
| ranked | 2 | 46/56 | 51/56 | 42/56 | 42/56 | 4.26 | 2.41 |
| ranked | 3 | 46/56 | 51/56 | 39/56 | 43/56 | 5.76 | 2.11 |

## Interpretation boundaries

The second panel tests the same locked choices with new samples and training seeds. It supplies no new researcher decisions. The agents shared a budget of two training experiments. The new policies add drafting steps, and ranking adds an independent reviewer. Model inference costs differ.

Each research session covered a batch of 56 problems with instructions to keep targets independent and isolate the selection packet. Filesystem and context separation relied on instructions. These are controlled simulated populations. Previous pilot results were available to the designer. No result from this follow-up was used to tune the policies.
