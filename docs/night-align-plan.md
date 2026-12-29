# Do broad tissue patterns and local details transfer differently?

Two RNA signals may rise together across a large tissue region yet differ from one spot to the next. A model can exploit that regional pattern and fail where the correlation changes. We will split **both the measured RNA and the training protein maps** into broad patterns and finer details. We then ask whether correcting for each image’s RNA correlations at each scale helps estimate relative protein abundance in another donor.

This is development on the same two tonsil donors used for the [first search](search-links.md) and [gene-pair test](night-balance.md). The measured targets are [probe totals relative to all pairs](night-margins.md). The study cannot establish physical protein interactions or changes over time.

## Same inputs and decisions

Preserve all 9,087 spots, the original 22 RNA proportions with the same denominator, relative distances and the original eight protein estimates. No new genes, library depths, absolute positions or test proteins enter the predictor. Hold out D1 and then A1+B1. Select on the other donor alone, validating one whole section at a time for A1 and B1, or one of the original four quadrants at a time for D1. Split before constructing graphs, ranks and covariance matrices. Use the complete available RNA map in each block separately.

**Primary prediction.** Fit separate regressions for spatial scales, adjusting RNA covariance in every image as described below. Select the best penalty per configuration by median source Spearman correlation across proteins after averaging validation blocks equally within protein. Keep the five best distinct configurations with this shared criterion. Break ties in listed order. Refit on all source sections and average the five predicted ranks equally. Require at least **0.72107289** median Spearman correlation and improved medians on both donors against the original 0.70607289 ensemble. Average images equally within donor, then donors within protein, then take the median over proteins. Report every protein, the mean across proteins, both donor medians and [local tile scores](search-cognate.md).

## Split each map into scales

1. Connect each spot to its 12 nearest other spots. Use symmetric edges if either spot selected the other. Weight by a Gaussian with width one median nearest-neighbor spacing. Order the eigenvectors of the unnormalized graph Laplacian from smoothest to most rapidly varying. Remove the constant vector explicitly. These orthogonal patterns let us split a centered map exactly into additive components.
2. Try three ways of grouping the ordered patterns. Split the nonconstant modes at fractions **1/64 and 1/8**, **1/32 and 1/4**, or **1/128, 1/32, 1/8 and 1/2**. Round cuts down. The first two partitions have three bands and the last has five.
3. Use standardized within-image RNA ranks, standardized log values or both. The log transform is log one plus RNA divided by its image mean for that gene. For every band in each image, project these inputs onto its modes. In the training images only, project the within-image protein ranks onto the same modes.
4. Measure the covariance of the RNA coefficients within each band as their cross-product divided by the image spot count. Rescale it to mean eigenvalue one. Blend this matrix with the identity, giving the measured matrix a weight of 0.15, 0.50 or 0.85. Multiply the RNA coefficients by the inverse square root of the blend, then scale the block to mean squared column length one per spot. This is partial whitening. It changes the relative emphasis on shared versus independent variation and retains every RNA direction.
5. Fit a ridge regression per band with equal image weight and an equal weight per spot within an image. For each configuration try one penalty across all bands from 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3 and 10. Reconstruct each predicted map by adding its predicted bands before ranking.

## What would identify the reason for a gain?

- **No covariance adjustment.** Keep the same selected configurations, penalties, scaling and all RNA dimensions. Replace each adjustment matrix with the identity and refit. Also allow identity models to select their own five configurations and penalties on source data.
- **Same spectrum, different directions.** Refit the chosen models using the same adjustment eigenvalues assigned to unrelated orthogonal directions. Use a Gaussian matrix with QR decomposition, shared across maps for each input width and seed. This keeps the matrix rank and spectrum while disrupting alignment with RNA correlations.
- **Same number of modes, different grouping.** Shuffle the nonconstant modes before splitting them into bands in each image. Preserve exactly the same band sizes, all modes and primary settings. Refit on the shuffled bands. For both random controls use seeds 71, 173 and 349 and average their individual scores. Also train and select a model with just one band and the same covariance adjustment grid.
- **Earlier methods.** Reproduce the original five-model estimator and the stronger shared-selection comparison from the gene-pair study, which scored 0.70764110 overall. Also report a fixed 50/50 rank blend of the primary prediction and original estimator. No secondary comparison can replace the primary.

Separately require at least +0.005 overall and positive gains on both donor medians against all three covariance controls to attribute a benefit to covariance adjustment. Use the same margins against shuffled and one-band controls to support the grouping by scale.

## What does the broad component represent?

For every image and protein, after prediction, project measured ranks onto the smoothest 1/32 of nonconstant modes. Report their share of the measured rank variance. Compare with three random projections using the same numbers of modes and seeds as above. Score the predicted and measured ranks separately in the smooth subspace and after removing it. Repeat the removal with equally many random modes.

Describe how the measured smooth component correlates with two RNA and geometry summaries at the same scale. Use the difference between mean RNA ranks of MS4A1, CD79A and CD19 and those of CD3D, CD3E, CD4 and CD8A. Also use the weighted number of nearby spots. These are possible indicators of tissue composition and sampling geometry. They cannot identify the cause of a spatial pattern. The held-out protein measurements enter these diagnostics only after all predictions have been made.
