# Conditional architecture rules

[Comparison](RESULTS.md) · [Methods](README.md)

The 42 rules got 253/336 source directions correct in leave-one-out tests (75.3%). Each prediction concerns the average effect across the four partner contexts. Target performance is measured separately.

For each bit subtract the off cue from the on cue. Compare that difference to the fitted cut. Each cell shows the number of earlier populations that favored the edit and the mean effect in percent of the local performance range. Positive favors on. The agent also sees a separate effect for each setting of the two other switches. A cut is specific to this simulator.

## DNN · Match a query to a candidate

Predict compatibility from two correlated five-dimensional embeddings with varying magnitudes.

| Edit | Cut | At or below cut | Above cut | Leave-one-out |
|---|---:|---:|---:|---:|
| Signed instead of absolute differences | -0.0801 | 1/5 · +1.29 | 3/3 · +35.88 | 3/8 |
| Coordinate products instead of sums | 0.2345 | 0/4 · -47.84 | 4/4 · +38.93 | 7/8 |
| Normalized products instead of the two vector magnitudes | 0.0226 | 0/4 · -29.65 | 4/4 · +25.53 | 6/8 |

## TABULAR · Encode partially observed measurements

Estimate a continuous response from eight signed readings and a binary observation mask.

| Edit | Cut | At or below cut | Above cut | Leave-one-out |
|---|---:|---:|---:|---:|
| Rescale zero-filled readings by observed fraction | -0.0932 | 0/3 · -52.37 | 4/5 · +34.92 | 8/8 |
| Use the mask vector instead of a mean with a fixed missing sentinel | -0.49775 | 0/2 · -9.60 | 6/6 · +20.19 | 5/8 |
| Opposite-half differences instead of the maximum | -0.6325 | 0/2 · -82.57 | 2/6 · -5.26 | 6/8 |

## TEMPORAL · Forecast from a wandering sensor

Forecast a scalar response from sixteen observed sensor levels with a drifting offset.

| Edit | Cut | At or below cut | Above cut | Leave-one-out |
|---|---:|---:|---:|---:|
| Successive differences instead of the final fifteen levels | -0.32545 | 0/2 · -31.81 | 6/6 · +35.05 | 6/8 |
| Endpoint instead of total trend | -0.0819 | 1/2 · -2.81 | 5/6 · +20.32 | 6/8 |
| Even-index change average instead of mean absolute change | 0.33305 | 0/3 · -61.21 | 4/5 · +21.46 | 6/8 |

## SLM · Continue a delimited token block

Predict a 16-way continuation from twelve symbols with an observed scope boundary.

| Edit | Cut | At or below cut | Above cut | Leave-one-out |
|---|---:|---:|---:|---:|
| Boundary token instead of a suffix average | 0.293 | 1/6 · -23.41 | 2/2 · +84.38 | 8/8 |
| Penultimate token instead of the token before the boundary | -0.2185 | 0/2 · -38.04 | 2/6 · -3.31 | 6/8 |
| Final token instead of a prefix average | -0.0019 | 0/3 · -35.15 | 4/5 · +45.85 | 5/8 |

## GR · Route retrieval through a category

Rank 16 next items in four categories from twelve interactions with unequal quality.

| Edit | Cut | At or below cut | Above cut | Leave-one-out |
|---|---:|---:|---:|---:|
| Restrict quality-weighted votes to the last category | 0.1391 | 2/5 · -8.20 | 3/3 · +47.84 | 5/8 |
| Use the penultimate instead of the first item | 0.0149 | 0/4 · -37.09 | 4/4 · +59.43 | 8/8 |
| Replace category votes with a recency ramp | -0.0105 | 1/5 · -18.03 | 3/3 · +11.78 | 6/8 |

## GR · Retrieve from a changing session

Rank 16 possible next items from twelve plays and a noisy relevance cue per play.

| Edit | Cut | At or below cut | Above cut | Leave-one-out |
|---|---:|---:|---:|---:|
| Softmax cue weighting instead of a full uniform histogram | 0.036 | 0/2 · -12.33 | 5/6 · +26.62 | 3/8 |
| Average the last four instead of the first four items | 0.0462 | 0/3 · -31.46 | 5/5 · +26.28 | 7/8 |
| Cue-weighted last four instead of the last item | -0.0031 | 0/3 · -57.76 | 4/5 · +33.30 | 7/8 |

## TABULAR · Predict a response with extreme readings

Regress a continuous response from six heavy-tailed channels with independent instrument gains.

| Edit | Cut | At or below cut | Above cut | Leave-one-out |
|---|---:|---:|---:|---:|
| Signed logarithms instead of hard clipping | -0.0304 | 0/2 · -25.53 | 6/6 · +14.69 | 8/8 |
| Threshold flags instead of mean absolute magnitude | -0.1872 | 0/2 · -21.10 | 6/6 · +32.41 | 6/8 |
| Cyclic neighboring products instead of a peak log channel | -0.2814 | 0/4 · -51.02 | 4/4 · +35.00 | 8/8 |

## SLM · Read the value at a queried address

Predict one of 16 symbols from eight distinct keys, their symbols and a query. Records form a ring.

| Edit | Cut | At or below cut | Above cut | Leave-one-out |
|---|---:|---:|---:|---:|
| Read the successor instead of the matching symbol | 0.0377 | 1/6 · -11.84 | 2/2 · +40.45 | 7/8 |
| Last instead of first symbol skip | -0.12585 | 1/4 · -32.61 | 3/4 · +4.41 | 3/8 |
| Query identity instead of a bag of symbols | 0.11185 | 0/4 · -23.93 | 4/4 · +55.89 | 8/8 |

## SETS · Summarize a translated point cloud

Estimate a scalar property of twelve unordered 2D coordinates with translation and anisotropic scale.

| Edit | Cut | At or below cut | Above cut | Leave-one-out |
|---|---:|---:|---:|---:|
| Channel spread instead of centroid | -0.0448 | 0/3 · -42.77 | 0/5 · -29.49 | 8/8 |
| Centered covariance instead of raw cross moment | 0.0864 | 0/4 · -16.32 | 4/4 · +46.46 | 8/8 |
| Coordinate spans instead of maxima | -0.18415 | 0/3 · -35.31 | 0/5 · -16.88 | 8/8 |

## SETS · Aggregate a variable-size bag

Predict a bag-level quantity from three to fifteen unordered two-channel readings.

| Edit | Cut | At or below cut | Above cut | Leave-one-out |
|---|---:|---:|---:|---:|
| Scaled sums instead of channel means | -0.0352 | 0/2 · -33.50 | 4/6 · +1.36 | 4/8 |
| RMS instead of maxima | -0.2325 | 0/4 · -39.39 | 3/4 · +24.65 | 5/8 |
| Expose size instead of the product of the two means | -0.21495 | 0/3 · -34.89 | 5/5 · +46.39 | 8/8 |

## TEMPORAL · Pool three noisy cycles

Forecast a scalar from three aligned cycles of eight readings, with drift across cycles.

| Edit | Cut | At or below cut | Above cut | Leave-one-out |
|---|---:|---:|---:|---:|
| Mean cycle instead of the latest cycle | 0.0217 | 1/4 · -18.08 | 4/4 · +22.35 | 5/8 |
| Last-minus-first phase vector instead of three cycle means | -0.1731 | 1/3 · -9.44 | 5/5 · +46.26 | 4/8 |
| Phase maxima instead of minima | -0.03655 | 0/2 · -59.17 | 3/6 · +21.85 | 4/8 |

## VISION · Recover local detail from a noisy tile

Regress a patch response from a single 8 by 8 tile with coarse two-pixel blocks, fine detail and brightness shifts.

| Edit | Cut | At or below cut | Above cut | Leave-one-out |
|---|---:|---:|---:|---:|
| Subpixel residuals instead of average pooling | -0.3764 | 0/2 · -38.16 | 3/6 · +13.19 | 4/8 |
| Subsampled pixels instead of row averages | -0.0429 | 1/4 · -1.57 | 4/4 · +43.59 | 6/8 |
| Mean horizontal edge strength instead of maximum intensity | -0.4641 | 0/3 · -64.68 | 4/5 · +44.75 | 6/8 |

## DNN · Calibrate six competing scores

Predict the relevance of the first candidate from six scores with a shared offset and request-specific scale.

| Edit | Cut | At or below cut | Above cut | Leave-one-out |
|---|---:|---:|---:|---:|
| Center before tanh instead of using bounded raw scores | 0.09355 | 2/5 · +3.56 | 3/3 · +49.42 | 4/8 |
| Replace the peak with scale-normalized bounded scores | 0.15905 | 4/5 · +4.01 | 1/3 · -11.63 | 5/8 |
| Replace the scale channel with three bounded pair products | 0.24165 | 0/4 · -33.07 | 4/4 · +41.71 | 8/8 |

## VISION · Read a low-resolution foreground

Estimate foreground response from an 8 by 8 field with a centrally shifted patch and global exposure variation.

| Edit | Cut | At or below cut | Above cut | Leave-one-out |
|---|---:|---:|---:|---:|
| Quadrant max instead of average pooling | -0.05005 | 0/2 · -21.25 | 5/6 · +16.00 | 5/8 |
| Padded spatial pooling instead of column means | 0.0823 | 3/6 · -11.61 | 2/2 · +49.19 | 6/8 |
| Global contrast instead of center intensity | -0.69855 | 0/5 · -36.62 | 3/3 · +62.89 | 7/8 |
