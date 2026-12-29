# Can a live signaling trace predict a later RNA profile in the same cell?

We found a second kind of paired endpoint. [Lane et al.](https://pubmed.ncbi.nlm.nih.gov/28396000/) measured live NF-κB activity and single-cell RNA in matched mouse macrophage-like cells. [GSE94383](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE94383) contains the trace, expression estimates and cell identifiers in three different files. The rows are in different orders. This is a test of temporal information without a tissue map.

The file audit used cell identifiers, time groups, trace values, the RNA matrix dimensions and gene names. We set these comparisons before fitting to expression values. We do not use inferred trajectory classes or goals chosen from held-out RNA.

## Define the split

- Join by exact cell ID. The metadata include 839 records plus a comment explaining 16 unmatched controls. The two measurement files have 823 shared IDs. Verify unique keys, complete matching and contiguous observed trace entries.
- Focus on the 368 cells with the same condition label and a terminal time of 150 minutes. Each has 32 recorded values. Use the first **17** only and leave 15 later readings unused. Use ID prefixes 1, 2, 3 and 4 for development (197 cells). Reserve 5, 6, 8 and 10 for the main test (171 cells). The prefixes group technical identifiers. We do not assume independent donors, capture chips or recording dates.
- With the same fitted models, evaluate the 300-minute endpoint on the remaining eligible unseen prefixes, 9 and 10 (68 additional cells). No training on 300-minute RNA. Prefix 10 is shared with the primary evaluation. This is a secondary shift in the endpoint time.
- The authors rescaled each trace using its own full minimum and maximum. **Renormalize each visible prefix to its own minimum and maximum before constructing any features.** That cancels the full-trace affine scaling up to rounding. Round renormalized readings to six decimals. Set a constant prefix to zero. The resulting current-value control knows the current level relative to earlier extrema. It could not be measured from one raw snapshot. This test concerns trace shape. It cannot compare absolute uncalibrated signal levels.

## What we will predict

The target is the within-group rank of each processed RNA measurement. Score Spearman across cells within each ID prefix separately, then average over prefixes and genes equally. Constant predictions or targets score zero. Restrict eligible transcripts using only development data, requiring positive values in at least 20% of the 197 training cells and variation within each training group.

Select 100 targets inside development. Hold out each of the four training prefixes once. Fit the current-value and ordered models separately and average their validation correlations with equal weight across methods and groups. Take the 100 highest mean scores, breaking ties by gene name. Use this one panel for every method. Also report all eligible transcripts and the 100 most frequently detected as checks against selection effects. A result on 100 selected targets does not apply to the entire transcriptome.

## How to forecast

Use the same kernel ridge method for every feature set. Use linear similarity plus a Gaussian similarity on standardized inputs. Standardize from training cells only. Set Gaussian width to the square root of the feature count and use equal averages of three penalties (0.01, 0.1 and 1). Balance prefixes, then cells. Average three predicted scores before ranking. No other hyperparameter search.

| Method | Visible readings |
| --- | --- |
| Current | Last visible level on the recalibrated trace |
| Two | First and last visible levels |
| Sparse | Five equally spaced readings including both ends |
| Summary | Current, mean, spread, first half and second half means |
| Sorted | Current and all earlier values sorted by size |
| **Ordered** | All 17 values in recording order |
| Reassigned | Apply the ordered model after moving earlier values between cells of similar current level within each test prefix |

For the reassignment control swap adjacent cells after sorting by current value, rotating the last three for odd counts. Every arm has access to the same prefix-based calibration, even the sparse ones. An improvement over sparse features cannot establish a reduction in measurement cost.

Freeze selections and forecasts before scoring any held-out expression. The primary test requires a mean correlation of at least **0.10** on the 100 selected targets, a gain of **0.030** over Current, and improvement on at least three of four test prefixes. For a stronger timing claim require a further 0.020 over both Sorted and Summary and a positive gain over Reassigned in all four groups. Neither a favorable individual gene nor the later time group can replace the primary result.

The deposited expression estimates and image tracking were processed by the original study. Our separation applies to modeling on those processed files. Paired prediction does not establish causality, cell interaction, or performance on primary tissue.
