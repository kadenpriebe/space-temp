# Is the finer variation missed by RNA visible in two halves of the protein counts?

The [spatial audit](night-align.md) found much less rank agreement between the RNA prediction and the measured protein estimates after broad patterns were removed. If the remaining differences mainly reflect count noise, two disjoint sets of protein counts may disagree there as well.

The [earlier count simulation](night-noise.md) changed the RNA available to the predictor. Here the RNA and the predictor stay fixed. **This is a diagnostic of the protein readout.** It cannot pass a [prediction goal](night-plan.md).

## Split counted pairs

1. Reproduce the original five-model ensemble on all 9,087 spots, with protein labels from the opposite donor only. Verify its rank fingerprints against the [earlier predictions](../results/night/align/predictions.csv) before the diagnostic. Use the same eight [relative abundance estimates](night-margins.md).
2. At each spot randomly assign each counted probe pair to half A or half B with equal probability. Keep both ends of the pair together. Preserve the eight named probes and group all other probes into a ninth category in each direction. This preserves the distribution of every scored total. Use 24 draws per section starting with seed 935113. Stop and report if a half has zero pairs at any spot.
3. For each half, divide each marker's total appearances by that half's total pairs at the spot. An identical pair contributes twice. Rank the spots separately within each section, marker and half, using average ranks for ties.

## Compare the missed variation

Use the [same graph](night-align-plan.md) to remove the smoothest 1/32 of nonconstant spatial patterns from **every** rank map. Within the remaining finer details, remove three directions from both halves by ordinary least squares.

- The original RNA prediction of that marker
- Total accepted protein pair counts per spot before splitting
- Total RNA counts per spot across the transcriptome

**Primary statistic.** Correlate the two residual maps at corresponding spots. This partial correlation is a descriptive score using measured outcomes. It neither updates a forecast nor estimates how well a new predictor would perform. Report each marker, the two donors and the median across markers. Average draws and sections within donors, then donors within markers. Do not treat draws, spots or sections as independent donors.

## Checks

- **Nearby locations.** Compare the same residuals after moving the second half to other locations in the same [eight-spacing tile](search-cognate.md). Order each tile by total probe depth, breaking ties by spot index. Swap adjacent pairs and rotate the last three locations when the size is odd. Leave singletons fixed and report how often that happened. This comparison asks whether the exact location matters beyond nearby spots of similar depth.
- **Constant pair composition.** Keep each half's pair counts at each spot. Independently draw its probe labels from the whole section's pooled distribution of directed pairs. This retains the depth pattern while removing local preferences in probe composition.
- **Opposite ends.** Compare the first probe alone in one half to the second probe alone in the other, then average over the two choices of half. This checks whether a result can survive changing which probe role contributes to the marker total.
- **Sensitivity.** Repeat the primary calculation on the full map, the broad component alone and after subtracting tile means. For each scale include unadjusted agreement, adjustment for only the prediction, only the depths and adjustment for all three plus ranks of the 22 RNA inputs.

Call the finer residual pattern detectable under this test only if on **each donor** the median correlation is at least 0.10, exceeds the nearby comparison by at least 0.05, and the constant-composition median has absolute value below 0.05. Require a median of at least 0.05 on each donor for the stronger claim of agreement across probe roles. These are working thresholds for this study. Report all results even if a threshold fails.

The two halves come from the same material, preparation, image and assay. Conditioning on the observed counts couples the draws. Shared technical variation, tissue composition and effects that the linear adjustment misses can survive. These tests cannot establish true protein levels, measurement repeatability across assays, binding, or changes in living tissue.
