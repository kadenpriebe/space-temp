# Can a short live signal history predict a different protein later?

A useful instrument should tell us something that a single image cannot. We will try a narrower, directly testable version of that idea in **human stem-cell cultures**. Can the last two hours of a live signaling reporter help us rank the levels of three different proteins measured after fixation?

[Teague et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10874454/) already established the importance of the integrated BMP signaling response for fate in this model. Their [data and analysis](https://github.com/idse/BMPintegral/tree/a1e30191aec6373194c8609f1a342915e8c8c773/figures/single_cell_history_analysis) make a different evaluation possible. We will forecast continuous ISL1, SOX2 and NANOG readouts within images from a different date. These are fixed measurements paired with the live tracks. This is a retrospective evaluation on a public study. The file audit has checked the registration, marker columns, dates and track counts. We have not scored any model on these outcomes before setting this plan.

## Split and time boundary

Train on the four fields of 210827. Set aside all six fields of 220928, in two wells. The dates include different experimental conditions. We also report a comparison training on the first field alone, the closest condition match identified from the original analysis.

Stop six 10-minute intervals before the last live frame. The lead to the last live frame is one hour. The exact elapsed time to the fixed stain may differ. Use the 13 observed SMAD4 nuclear-to-cytoplasmic ratios at consecutive frames through the cutoff. Require finite ratios and an unbranched path over that history. Never interpolate a gap. Register a prediction for every eligible cell at the cutoff, including those subsequently lost. For scoring require a continuous unbranched track to the final image and the unique fixed-cell registration in the released matched histories. Tabulate each loss reason. The original tracking is retrospective.

## What each comparison sees

The reference uses each cell's latest SMAD4 reading, current H2B, position, nuclear shape and local cell density. It also sees the current SMAD4 neighborhood and past movement, shape, H2B and density summaries. That makes it a strong baseline for asking whether **earlier SMAD4 measurements** add anything once ordinary tracking and appearance are available. Build input ranks within the visible field before determining which cells will have paired targets. Exclude time after the cutoff, position identifiers, well, condition and all fixed-image channels.

| Arm | Changes relative to the reference |
| --- | --- |
| Appearance | Remove SMAD4 at all times |
| Single image | Remove the tracking history and keep the current image alone |
| Reference | Tracking history and only the current SMAD4 map |
| Two readings | Add the first focal SMAD4 reading as well |
| Average | Add the focal cell's mean over all 13 readings |
| Unordered | Add mean, standard deviation, minimum and maximum over 13 readings |
| **History** | Add those four summaries, first reading, linear trend and first-half versus second-half contrast |
| Reassigned | Replace earlier SMAD4 histories with another cell's past from the same field matched approximately on current signal |
| Spatial history | Use history and summaries of how the local mean of nearby cells' SMAD4 changes |

Use up to six nearest other measured nuclei for local summaries at each time. The focal history and its controls all share the same starting reference. The reassignment is deterministic within each image using adjacent pairs after sorting on the current measurement. Keep other channels and the latest reading unchanged. Also evaluate the same arms over four hours, separately comparing the two-hour arm on the longer roster. These sensitivities cannot replace the primary comparison.

## Fitting and scoring

Use ridge regression on within-field rank features and a nonlinear alternative that adds a Gaussian kernel to the linear kernel. Compare two kernel widths and six regularization strengths. Select the configuration separately for each arm by average held-out field correlation over all three markers, rotating the four training fields. Fit on ranks of the registered protein levels within each training field. Give fields equal training weight. For the one-field check use the settings selected on the four-field training date. No model choice uses test outcomes. Freeze prediction checksums before the cross-date evaluation.

Use Spearman rank correlation across the scored cells within each field for each marker. Average fields within well, then wells, then markers equally. Show every well, field and marker. For a constant forecast assign zero correlation. Any marker with a constant outcome or a field with fewer than five scoreable cells makes the main test inconclusive.

**The history arm must beat the reference by at least 0.030 mean correlation, improve both wells and improve at least two markers.** A second, separate interpretation requires a positive gain over the reassigned control for a cell-specific claim. To claim a benefit of dense sampling require at least 0.020 beyond two readings and positive gains in both wells. Compare against the average and unordered arms before interpreting timing. To claim added spatial information require the spatial history arm to beat the history arm by 0.020 and improve both wells.

These are engineering targets, not significance tests. Six fields from two wells on one held-out date cannot establish reproducibility across labs. This is a study of measured marker levels in a 2D system. It does not establish that fluorescence reflects a causal mechanism or that intact organoid measurements will give the same result.

## Additional registration check

The source files also contain direct registrations for cells outside the released subset with a history extending back to the start. Before fitting, we will repeat the forecast on the larger directly registered roster, training on direct matches from the first date. We will also score the original trained model on the larger second-date roster. Compare with restricting to the original matched histories. This audit can expose sensitivity to which tracked cells get included. It cannot replace the narrower primary test.
