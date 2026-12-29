# Can we forecast a change that has not started yet?

A second noisy reading of a constant signal can improve a prediction of its level. The [five-reading result](night-atlas-score.md) is compatible with that explanation. A harder question is which cells will brighten relative to other cells **between two future windows**.

## Forecast a difference without reusing the current reading

Keep the [EPIC split](night-catalog.md), the [17-frame history requirement](night-spacing-plan.md), the first frame with 200 named nuclei and every forecastable cell. The movie at the cutoff is frame 0. Use no later values to construct predictors.

| Interval | Use |
| --- | --- |
| −16 through 0 | Model input |
| +1 through +3 | Early future brightness, average three values |
| +4 and +5 | Continuity check only |
| +6 through +8 | Late future brightness, average three values |

For each nucleus predict **late minus early** on the original fluorescence scale divided by the cutoff interquartile range. Requiring two future windows removes the automatic association that can arise when subtracting a noisy input from the target. It cannot eliminate time-correlated noise, reporter maturation, changing background or errors in tracking. This concerns future changes. A trend may already be in progress at the cutoff.

Score complete named tracks only. Require at least ten scored nuclei per movie, no substitution of daughters and a finite signal at each of the six required future frames. Score Spearman correlation across nuclei per movie, giving constant predictions or outcomes zero. Average movies per gene, then genes equally. Report counts of forecast and scored cells and genes. As a check on changes in image gain, also score the change between early and late **within-movie ranks** on the same tracks, with no retraining.

## Fixed prediction rules

The [earlier experiment](night-spacing-score.md) already scored some of these frames and used these same genes. This test is exploratory. Publish predictions before resolving the new outcome. Train on the 85 development genes only, with equal weights for genes, then movies and retained tracks. Convert the training changes to centered percentile ranks in each movie. Do not use reporter name, strain, time of acquisition or future visibility as features.

Use the same predictors for each representation. Standardize on the weighted training set. Average three ridge regressions with penalties 0.1, 1 and 10, then combine that estimate equally with an average of three neural networks. Use two hidden layers of 64 units with SiLU activations, 0.1 dropout, 1,600 updates of AdamW at 0.001, batch size 256 sampled by training weights, squared loss and seeds 17, 83 and 229. No model searches.

| Input | Features |
| --- | --- |
| Current | Current signal, rank, geometry, lineage and neighborhood summaries as in the prior experiment |
| Summary | Current plus the mean and standard deviation of each feature over the preceding 16 frames |
| Sorted | Summary plus four means of consecutive groups of four values after sorting each earlier feature independently |
| **Ordered** | Summary plus means of the four successive four-frame intervals in time order |
| Scrambled | As Ordered, with one fixed random permutation of the 16 earlier frames per movie, used in training and testing |
| Focal | Ordered with the explicit neighborhood features removed throughout |
| No signal | Ordered with fluorescence, fluorescence ranks and all neighborhood summaries removed |
| Raw slope | Mean fluorescence in the last four earlier frames minus the first four |

For a fixed-model control reverse the earlier time order at prediction time only. Also score the earlier fluorescence mean as a prediction of the future **level** and test that level itself as a predictor of change using only earlier readings.

## Decisions and independent recording check

The primary signal requires Ordered at least **0.10**, at least **0.030** above Current, and more than half of the 30 test genes improved. All 30 must be represented. Evidence for chronology requires this primary result, a further 0.020 over each of Summary, Sorted and Scrambled, and a positive gain over each on the future rank change. Report the range of gains after omitting each gene in turn. Report individual genes without picking winners.

For genes with multiple movies, pair snapshots by exact nucleus name across every ordered pair of recordings. Compare predictions from recording A with future changes in B. Require the full past in A and the scorable future in B, with at least ten shared names. No future from A is needed. Average directed pairs per gene and then genes equally. Report all pairs and a subset with disjoint recorded and filename dates. Compare agreement on future levels, and prediction of changes by Ordered, Current and the raw slope. This checks reproducibility of a shared developmental pattern. The cells in separate embryos are distinct, and the frame durations can differ. A favorable subset cannot substitute for the primary result.
