# Can comparisons between RNA signals improve the protein estimates?

A spot can be rich in one RNA because it contains more of a cell type, or simply because many immune cells contributed signal. One possible clue is **how strong one gene is compared with another at that spot**. The eight protein targets are [relative probe totals](night-margins.md). Each has a denominator involving many markers outside the RNA panel. A collection of RNA comparisons might help approximate tissue composition even when the mapping between overall abundance and cell mixture changes across donors.

The [previous spatial search](search-links.md) included products of a gene with its own neighborhood. The [kernel](night-rna.md) and [graph](night-graph.md) searches could learn interactions indirectly. This test explicitly compares every pair of RNA channels, before or after spatial averaging, and checks whether equally flexible curves of individual genes work just as well. It studies fixed tonsil sections and gives no direct evidence about physical contacts between proteins.

## Preserve the original goal

Use all 9,087 spots, the same 22 RNA fractions normalized by the original full transcriptome total, the same eight abundance proxies and relative distances only. No extra genes, depth estimates, absolute positions, donor labels as features or test proteins. Hold out D1, then A1 and B1 together. The two training images serve as validation folds for one direction. For the single training image use the original four quadrants. Split before computing features. All operations that use a whole map are repeated separately within each training, validation or test image.

**The primary prediction is the pair model selected in the training donor.** Recompute the original five-model ensemble. Require a median correlation at least **0.72107289** and higher medians on both donors than that ensemble. Calculate Spearman correlations per image and protein, average images within donors, then donors within each protein and take the median over proteins. Report the protein mean, individual markers and [within-tile variation](search-cognate.md). This is development on familiar donors. A pass would need replication on independent sections.

## Build the predictors

1. For each gene, cap extreme RNA proportions at the 99.5th percentile of the positive values in that image and divide by the resulting image mean. Leave a missing gene at zero. A value of one now indicates the gene’s typical signal on average in that image.
2. Keep these scaled values at each spot and also compute three distance-weighted means, including the center spot. Use Gaussian widths of 0.69, 1.45 and 2.75 typical nearest-neighbor spacings with up to 59 other spots, or 1, 2.4 and 5 with up to 159.
3. Give every model the same basic features. Include ranks and log-transformed scaled signals at all four scales. Also average the original RNA ranks over each neighborhood without the center spot.
4. **Pair model.** At each scale add all 231 signed contrasts $(a-b)/(a+b+c)$ of two different scaled gene signals. A positive number means the first gene is relatively stronger. Adding $c$ shrinks the contrast toward zero when signals are weak. Try 0.25 or 2 for $c$.
5. **Single-gene curves.** Give each of the 22 genes eleven fixed reference levels instead of another gene, using the same formula and the same settings. The reference levels range from 1/32 to 32 in powers of two. This gives the control 242 additional columns at each scale. **Basic model.** Keep only the shared features.

Center and standardize the columns within each image, leaving constant features at zero. Scale the basic and extra blocks separately to mean squared row length one. Give the extra block a relative squared weight of 0.125, 0.5 or 2. Fit ridge regression with equal training weight per image and equal weight per spot in an image. Try penalties of 0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03 and 0.1. Train on either centered ranks or normal quantiles of the same within-image protein ranks. There is no change to the measured target used in scoring.

## Lock selection and controls

For each combination of scales, contrast constant, block weight, training target and penalty, average validation correlations equally over source blocks for each protein. Give each protein a selection score halfway between its own validation correlation and the median validation correlation across all eight proteins. At each protein keep the best penalty per distinct configuration, take the top five configurations where available, and average their predicted ranks equally. Break ties in the order of the settings listed above. The same selection rule applies to the single-gene and basic controls. Basic has four configurations, with no contrast constant or block weight.

Report two additional checks. First, choose five pair configurations by the shared median alone for every marker. Second, average the ranks of the primary and original ensembles equally. Neither can replace the primary prediction. To support a specific benefit of comparisons between genes, separately require a gain of 0.005 over both Basic and Single-gene curves in the overall median, with a positive gain over both in each donor median. Report all source choices and comparative results even on failure.
