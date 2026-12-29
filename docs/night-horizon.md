# How early can a live movie help forecast protein levels?

**With nearly 18 hours left in the movie, a cell’s signaling history helped predict the protein levels its descendants would have after fixation.** At hour 24, ordinary tracking and one current SMAD4 image gave an average rank correlation of 0.290. Adding the cell’s own earlier signaling raised it to 0.453. Adding the history of nearby cells brought it to 0.518. The benefit of the cell’s own history survived a stricter comparison with identical model settings, but the extra gain from neighbors disappeared.

The [plan](https://github.com/kadenpriebe/space-temp/commit/8d193658cb578273a4fa302afbdabebcb4e54ed2) preceded fitting these curves. This is an exploratory analysis of [Teague et al.’s human stem-cell movies](night-teague.md). We had already analyzed the same terminal stains in the [day-long history test](night-lineage.md). The movies follow cells in a two-dimensional culture across two recording dates in one study. Every ten minutes a fluorescent nuclear marker, H2B, helps locate the cells. The ratio of SMAD4 fluorescence inside and outside each nucleus provides a readout of signaling.

## What is being predicted?

Suppose one cell visible at hour 24 later divides. Its two daughters have ISL1 levels at the 30th and 80th percentiles in that field. The mother receives **one forecast** and its observed target is the 55th percentile. We repeat this calculation separately for ISL1, SOX2 and NANOG using every uniquely matched descendant. A cell that leaves no matched descendants still receives a forecast but contributes no score to the main comparison.

We train on four fields from August 2021. At each cutoff we stop the live graph, work backward through observed parents and issue forecasts for every eligible cell in six fields from September 2022. Once all forecasts are ready, we trace the registered final cells backward for scoring. The test movie ends at 41 hours 50 minutes, with fixation later. The exact interval to fixation is unknown.

A score is the Spearman correlation between predictions and measured targets within one field and marker. We average the three fields in each well, then give the two wells and three markers equal weight. A score of 1 means correct ordering. Zero means no rank correlation. Tables round to three decimals after computing the differences.

## The planned comparison

**Tracking** uses movement, nuclear appearance, position, neighboring density and past divisions. **Current** adds the latest SMAD4 reading and nearby SMAD4 in the same image. **Ordered** adds the cell’s earlier average SMAD4 and the averages in four successive time intervals, following ancestors through divisions. **Spatial** also includes earlier averages for up to six nearby cells with measured signal at each time.

| Hours observed | Tracking | Current | Ordered | Spatial | Ordered gain over Current | Gain in well 1 | Gain in well 2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | -0.048 | -0.058 | -0.022 | -0.029 | +0.036 | +0.172 | -0.101 |
| 12 | 0.017 | 0.105 | 0.072 | 0.064 | -0.034 | +0.203 | -0.271 |
| 18 | 0.019 | 0.171 | 0.305 | 0.369 | +0.134 | +0.196 | +0.072 |
| 24 | 0.230 | 0.290 | **0.453** | **0.518** | +0.163 | +0.185 | +0.141 |
| 30 | 0.154 | 0.110 | 0.373 | 0.424 | +0.263 | +0.401 | +0.125 |
| 36 | 0.090 | 0.097 | 0.397 | 0.456 | **+0.300** | +0.288 | +0.313 |
| 40 | 0.284 | 0.276 | 0.443 | 0.489 | +0.167 | +0.196 | +0.139 |

The first cutoff to pass the benchmark was **18 hours**, followed by another at 24 hours. We required an Ordered score of at least 0.30, a gain of at least 0.030 over both Current and Tracking, and positive gains against both in each well and for at least two markers. All five cutoffs from 18 hours onward passed, with positive gains for all three markers. At 24 hours Ordered exceeded Current by 0.212 for ISL1, 0.106 for SOX2 and 0.171 for NANOG.

**The largest gain and best absolute forecast occurred at different times.** The gain over Current peaked at 36 hours, partly because Current performed poorly there. Ordered itself scored highest at 24 hours. Each point combines a different observation window, lead time and set of visible cells.

## Which parts of the movie helped?

All methods in this table use the same ordinary tracking and the Current image. Ends adds just the first SMAD4 reading. Five visits uses the start, three evenly spaced intermediate measurements and the current image. Mean summarizes every available prior reading. Sorted gives the model the same four interval averages as Ordered, sorted by value. Reassigned gives the fitted Ordered model another starting family’s earlier signal, matched on current SMAD4, H2B and division count.

| Hours | Ends | Five visits | Mean | Sorted | Ordered | Reassigned |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | -0.043 | -0.027 | -0.004 | -0.002 | -0.022 | 0.023 |
| 12 | 0.129 | 0.169 | 0.094 | 0.059 | 0.072 | 0.054 |
| 18 | 0.192 | 0.177 | 0.187 | 0.296 | 0.305 | 0.263 |
| 24 | 0.295 | 0.327 | 0.347 | 0.477 | 0.453 | 0.239 |
| 30 | 0.103 | 0.247 | 0.278 | 0.432 | 0.373 | 0.180 |
| 36 | 0.095 | 0.148 | 0.233 | 0.418 | 0.397 | 0.078 |
| 40 | 0.274 | 0.313 | 0.347 | 0.450 | 0.443 | 0.207 |

The [sampling checks](../results/night/horizon/thresholds.csv) required a gain of at least 0.020 overall and a positive gain in both wells.

- **Sampling frequency.** Ordered beat Five visits by this margin at every cutoff from 18 through 40 hours. The comparison leaves open whether a better choice of five visits would suffice.
- **Order.** Ordered never cleared the margin over Sorted. A model can extract useful information from how high and low the interval averages were, even when their chronology is hidden.
- **Cell identity.** Ordered beat Reassigned from 24 hours onward. Swapping histories also disrupts other associations, so this supports keeping signals linked to their cells without isolating a biological mechanism.
- **Location.** Spatial beat Ordered from 18 through 36 hours. At 40 hours the average gain was 0.046 but well 1 lost 0.001. The extra readings may reflect shared environment, tracking, imaging conditions or related cells nearby.

## What if every model uses identical settings?

This **post hoc check** addresses a concern that arose after the first run. We selected from the same 14 settings for each fitted model by leaving out one training field at a time and averaging across all seven cutoffs. The training data favored different amounts of regularization, which limits how closely the model can fit individual examples. For example, the chosen penalties for Current, Ordered and Spatial were 0.001, 0.100 and 0.300 respectively.

We averaged each setting’s validation score equally across all eight fitted models using only the training date. That picked the mixed kernel with penalty 0.001 for everyone. Current and Tracking kept their original settings. We repeated the seven comparisons with this shared setting.

| Hours | Current | Ordered | Spatial | Ordered gain over Current | Gain in well 1 | Gain in well 2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | -0.058 | 0.015 | 0.000 | +0.073 | +0.076 | +0.070 |
| 12 | 0.105 | 0.124 | 0.108 | +0.019 | +0.107 | -0.070 |
| 18 | 0.171 | 0.190 | 0.217 | +0.018 | +0.078 | -0.042 |
| 24 | 0.290 | **0.370** | 0.369 | +0.080 | +0.149 | +0.012 |
| 30 | 0.110 | 0.275 | 0.288 | +0.166 | +0.293 | +0.038 |
| 36 | 0.097 | 0.235 | 0.257 | +0.138 | +0.232 | +0.044 |
| 40 | 0.276 | 0.350 | 0.381 | +0.075 | +0.151 | -0.002 |

**Only 24 hours still crossed the full benchmark**, with a margin of just 0.005 over Tracking in well 2. At that cutoff Spatial trailed Ordered by 0.001 and Five visits beat Ordered in well 2. The choice of settings also reversed the comparison between Sorted and Ordered at several cutoffs. This limits claims about the earliest useful time, the need for dense spatial sampling and the importance of chronology.

## How much did tracking and family membership matter?

Eligibility requires a time-zero ancestor, all five scheduled SMAD4 readings, at least 80% of the readings overall and at least half in each quarter. At 24 hours, **288 of 509 visible cells** were eligible. Of those, 91 had no track reaching the end and four had only unmatched descendants. The 193 scored cells included 74 with a single match and 119 with several. Their targets used 367 of 943 uniquely registered terminal cells.

The last three columns show **Ordered minus Current** after changing only how scores are calculated. Family gives each starting family one vote. Fixed uses the same 109 starting families and the same terminal targets throughout, averaging forecasts from every eligible member, including those with no match. Consecutive requires uninterrupted tracking from the cutoff to the last frame. At 6 and 12 hours this left fewer than five cells in one field.

| Hours | Visible | Forecast | Scored | Consecutive cells | Family gain | Fixed gain | Consecutive gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 273 | 209 | 130 | 49 | -0.009 | +0.005 | Inconclusive |
| 12 | 332 | 221 | 141 | 66 | -0.008 | -0.061 | Inconclusive |
| 18 | 400 | 258 | 167 | 85 | +0.119 | +0.160 | +0.167 |
| 24 | 509 | 288 | 193 | 108 | +0.206 | +0.222 | +0.233 |
| 30 | 727 | 337 | 250 | 174 | +0.255 | +0.300 | +0.320 |
| 36 | 903 | 368 | 292 | 231 | +0.337 | +0.359 | +0.321 |
| 40 | 987 | 373 | 334 | 305 | +0.204 | +0.158 | +0.170 |

The gains from 18 hours onward remained positive in each of these tests. Even the fixed families represent a selected subset with good tracking. Fields in well 2 contributed as few as eight scored cells. The same families recur across time points, and the tracking itself was reconstructed retrospectively. These two wells on one held-out date provide limited evidence about new cultures.

**Implication for Space-Temp.** A useful next test would compare a few carefully timed signals with interval averages over the first 24 hours in independent wells. Preserve cell identity through division and keep ordinary tracking as a control. This analysis supports testing the value of a cell’s own history. The evidence for paying extra to measure every neighbor at high frequency is weaker.

## Reproduce

Run from the repository root with the project installed. The [loader](night-teague.md) checks two pinned data files and uses local copies when available. The [protocol](night-horizon-plan.md) describes the roster, controls and scoring rules.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m space_temp.night_horizon
diff -r results/night/horizon runs/night/horizon
python -m unittest discover -s tests -p test_night_horizon.py
```

[Code](../src/space_temp/night_horizon.py) · [Tests](../tests/test_night_horizon.py) · [Selection](../results/night/horizon/selection.csv) · [Coverage](../results/night/horizon/coverage.csv) · [Curves](../results/night/horizon/curve.csv) · [Fields](../results/night/horizon/fields.csv) · [Decisions](../results/night/horizon/thresholds.csv)

[Shared setting curves](../results/night/horizon/shared.csv) · [Shared setting fields](../results/night/horizon/shared_fields.csv) · [Shared setting decisions](../results/night/horizon/shared_thresholds.csv)
