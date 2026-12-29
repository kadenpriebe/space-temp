# Can nearby frames make two readings more reliable?

A change in measured brightness can reflect the amount of tissue assigned to a cell, a change shared by the whole movie or the cell’s own trajectory. We will check whether the frames closest to hours 0 and 4 help estimate those two readings before forecasting hour 8.

This is a development test on familiar data. The [earlier geometry result](night-time.md), [weighting checks](night-weighting.md) and [drift analysis](night-drift.md) informed this design. We also examined the original cutoff histories. The sampled volumes and typical signal varied across frames. Those patterns need no hour 8 readings to identify. No choice below will depend on the new forecast scores.

## Primary rule

1. Use the [existing normalization and track definitions](temporal.md). At each frame divide integrated brightness by sampled volume, then divide by the median brightness per voxel across all measured positions at frame 20. Build a roster of uninterrupted tracks observed from frame 0 through frame 20. Compute all common adjustments on the full cutoff roster in that movie, before checking which cells survive to frame 40. Require all 21 measurements for this analysis and verify the published counts.
2. Estimate the beginning reading from frames 0, 1 and 2 and the current reading from frames 20, 19 and 18. In each triple, give the endpoint weight 3, the next closest frame weight 2 and the furthest weight 1. To account for changes shared by the movie, add to each nearby reading the median across tracked cells of the endpoint reading minus the nearby reading. Use a paired difference so the same cells contribute to both readings.
3. Downweight measurements where the sampled volume looks unusual for that track. Divide each volume by the frame median over cutoff tracks. Divide this relative volume by its own track median over all 21 frames. Call the result `r`. Multiply the frame weight by the smaller of `r` and `1/r`. A relative volume twice or half the usual value halves its weight. Normalize weights within each triple, then average the two endpoint estimates equally.
4. Add a geometry correction learned from the training movies. Fit the [ordinary ridge correction](night-time.md) with the adjusted average as the starting prediction. Use mean depth over 21 frames and the change in distance to the closest other measured position from frame 0 to 20. Use physical 3D coordinates and all measured positions in each frame. Give each training movie equal total weight, standardize on training rows alone, and apply penalty 0.5 to all coefficients including the intercept.

## How the idea could fail

The **only primary forecast** uses all four steps. Its mean absolute error must be at most **0.14148 by held-out movie** and **0.15135 by held-out date**, with equal weight to each of the three evaluation movies on both splits. Keep all 56 original scored tracks. Fit only the original start window of the other eligible movies. No other recordings, model search or test labels can enter a fit.

- Compare the latest reading, the average of the two unadjusted endpoints, and that average with the original geometry correction.
- Cross common-shift correction on or off with volume weighting on or off. Keep the same six brightness measurements and refit geometry for each. Report each version without geometry as well. To credit either adjustment, removing it must worsen the primary forecast on both original splits.
- As a timing control, replace the four nearby frames by frames 8, 9, 11 and 12. Use triples 0, 8, 9 and 20, 12, 11 with the same weights and corrections. A tie or improvement weakens the case for sampling near the endpoints.
- Fit on the three original movies together and apply every rule without adaptation of the fitted coefficients to the [additional recordings](night-holdout.md). Report the ten ablation movies by filename prefix and date, each condition by prefix, all ten by retained-track count, and the seven WKS220 movies separately. The primary rule must beat both unadjusted averaging and carrying the current signal forward on the ten-movie prefix score and the WKS220 score to support transfer. Report reversals. These recordings were used in earlier comparisons.

A drop in error can reflect a better estimate of fluorescence. It cannot establish a mechanism, separate imaging drift from common biology, or establish how reliably cells could be tracked with fewer frames. Include losses, per-movie scores and comparisons on the same cells for every rule.
