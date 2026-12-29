# Which model should we trust at each spatial scale?

The [spatial decomposition](night-align.md) found that broad patterns contribute much of the rank agreement between measured and predicted maps. Other differences remain predictable after removing those patterns. One model might locate a region rich in a marker, while another better ranks neighboring spots within that region. We will estimate how much to trust each using held-back **training** images.

All three tonsil sections are familiar. This is a development test on two donors. Stay with the same 9,087 locations, 22 RNA proportions, relative distances and eight [protein abundance estimates](night-margins.md). Keep the [original scoring rules](night-plan.md). Hold out A1+B1 together, then D1. The held donor supplies its measured RNA map and locations only.

## Predict each training block without its proteins

Treat A1 and B1 as separate blocks. In D1 use the four original quadrants. In each training donor hold one block aside and fit these five predictors from the remaining blocks.

| Predictor | What it uses |
| --- | --- |
| Original | The [earlier five-model ensemble](search-links.md) |
| Pairs | The [shared-selection comparison](night-balance.md) with contrasts of every pair of RNA features |
| Local | Only RNA in each spot, using the [local ridge and kernel search](night-rna.md) |
| Adaptive | The same [search](night-rna.md) using neighborhoods weighted by RNA similarity |
| Regional | The [graph model](night-align.md) with multiple spatial bands and no covariance adjustment, tuned separately |

Repeat each model's selection **inside** that fit. If only one training section remains, divide it into quadrants again for selecting base models. Otherwise withhold one remaining block at a time. Split before calculating graph features, ranks or image statistics. No protein in the held training block may choose the configuration used to predict it. Save the scores and fingerprints of these out-of-fold predictions. Then train each predictor on the full training donor with the same internal selection it used in the earlier experiment.

## Learn the combination

1. Within each training block, rank each out-of-fold prediction and the protein measurement separately. Center the ranks and divide by the number of spots. Split each into the smoothest 1/32 of nonconstant graph patterns and the remaining detail using the [same graph](night-align-plan.md) for all six maps.
2. Fit two sets of five nonnegative coefficients, one for the broad and one for the finer component. Within each block and marker, minimize squared error divided by the sum of squares of that marker's measured component. Give each block equal weight. Regularize with a squared penalty toward weight one on the Original predictor and zero elsewhere. The weights need not sum to one. This permits scaling the broad and finer predictions differently.
3. Fit a separate regression for each marker. Also fit a shared regression giving each marker equal weight. For both, use penalties of 0.003, 0.03 and 0.3. **Average all six coefficient vectors equally** for each marker and component, with no search among them.
4. At prediction time, decompose each refitted predictor's ranks within the new image. Apply the training weights to each component and sum both predicted components before ranking. This is the sole primary model. The code must recover the original and earlier shared-pair scores before reporting.

## Controls

Keep every underlying map fixed. Compare the five individual predictors and their equal rank average. Learn weights with the same procedure using no spatial split, using a cutoff of 1/64 or 1/16, or using random patterns with the same count as 1/32. For the random check, average scores over seeds 71, 173 and 349. Also report the primary split with only marker-specific or only shared regressions and with either broad or fine weights replaced by the original model alone. None can replace the primary result.

**Performance goal.** Require a median rank correlation of at least 0.72107289 and improvement over Original in both donor medians. Score each protein within each image, average images within each donor, then average donors per protein and take the median over proteins. Report the mean, every protein and both donors as well.

**What would count as a benefit of scale-specific weights?** Require at least 0.005 gain over both no split and the matched random split in the overall median with positive gains over both in each donor. Separately require a gain of 0.010 over Original on the median correlation of finer details alone, a positive detail gain in each donor, and a loss no larger than 0.005 on the median broad component to support improved local resolution. Use the same fixed 1/32 separation to evaluate every model regardless of which partition it used to fit. Include the earlier within-tile check as a second definition of local variation.
