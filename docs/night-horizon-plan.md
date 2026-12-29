# When does signaling history add enough to be useful?

A long movie can help for different reasons. A later image is closer to the outcome. A longer record may reveal a pattern. Cells can also divide or disappear from tracking. We will compare forecasting methods **at the same observation time on the same cells**, then check whether any advantage survives holding the starting families fixed.

This is an exploratory reuse of the [Teague recordings](night-teague.md). The late protein levels already appeared in the [day-long ancestry test](night-lineage.md). This plan precedes fitting the new curves. It cannot turn the data into an untouched replication.

## One forecast per living cell

Use the authors’ nominal time origin at live frame 5. Stop independently at **6, 12, 18, 24, 30, 36 and 40 hours**, with six frames per hour. The last live image is at 41.5 hours on the training date and about 41.83 hours on the test date. Fixation follows later.

1. Construct each live graph through that cutoff. Discard every edge ending later before counting branches. Walk backward from each current nucleus along its unique incoming links. A division can give two current cells a shared early history. A missing frame stays missing.
2. Require a finite SMAD4 ratio at the start, cutoff and the three equally spaced intermediate visits. Require at least 80% of possible readings and at least half of the readings in each quarter of elapsed time. Use the same eligible cells for all methods. No future survival, branch, verification or registration flag is an input.
3. Give each eligible cell one forecast for each fixed marker. After prediction, walk each uniquely registered final nucleus backward through the archival links. If it has a measured ancestor at that exact cutoff, assign it to that ancestor. Links may span missed detections. Never guess the identity of a missing ancestor. A terminal cell contributes to at most one prediction at each cutoff.
4. Rank each of ISL1, SOX2 and NANOG among all uniquely registered final cells within the field. The target for a current cell is the mean percentile rank among its registered descendants, including itself if it did not divide. All current cells with at least one such descendant count equally. Unmatched cells retain a forecast but no score. Report how many cells are eligible, have no terminal track, have only unmatched descendants, have a single match or have several. This is prediction of the observed descendants’ average state, conditional on tracking.

## Which observations pay off?

| Model | Inputs |
| --- | --- |
| Tracking | Current and past H2B, nuclear size and shape, position, local density, movement, branch timing and observed track coverage. No SMAD4 levels. |
| Current | Tracking plus the latest SMAD4 reading and nearby readings in that image |
| Ends | Current plus the time-zero reading |
| Five visits | Current plus time zero and the three intermediate readings in order |
| Mean | Current plus the mean of all measured earlier SMAD4 readings |
| Sorted | Mean plus the four earlier quarter means sorted by magnitude |
| **Ordered** | Mean plus those same four means in time order |
| Spatial | Ordered plus four quarter means of surrounding SMAD4 |
| Reassigned | The frozen Ordered model with earlier molecular summaries reassigned across starting families |

Compute local density from up to six nearest other nuclei and nearby SMAD4 from up to six nearest other nuclei with measured signal. Neighborhoods include all cells visible in the frame. Tracking includes quarter summaries of H2B and area. The reassignment uses one-to-one minimum squared distance on within-field ranks of current SMAD4, H2B and branch count, forbidding a donor from the same time-zero family. Pair before checking outcomes. The five visits concern molecular measurements only. Every arm has access to the same ordinary tracking.

Rank inputs within the full eligible field at each cutoff. Within each training field rank the descendant averages for supervised learning. Use equal field weights and equal cell weights within fields. Train separately at every cutoff on the four fields of 210827. Use [the same kernel ridge grid](night-lineage-plan.md) of two kernels and seven penalties per arm. Select a single setting per arm for all seven times by averaging leave-one-training-field-out rank correlations equally over cutoffs, validation fields and markers. Refit on all training fields. Issue every 220928 prediction before resolving the test outcomes. No test-based choice of model or setting.

## Read the curves

Calculate Spearman correlation across scored cells in each field and marker. Average fields within each well, then wells and markers equally. Show both test wells. Assign zero to a constant prediction. A constant target or fewer than five scored units in any field makes that summary inconclusive.

- **Peak added value** is the largest Ordered minus Current correlation across the seven cutoffs. Report all seven, including losses. A peak is descriptive.
- **Earliest useful time** requires Ordered to reach 0.30 overall and beat both Tracking and Current by at least 0.030 overall, in each well by a positive amount and for at least two markers by a positive amount. Report the first single crossing and the first pair of consecutive crossings. These are engineering benchmarks.
- **Sampling checks.** At each time compare Ordered with Five visits, Sorted and Reassigned. Compare Spatial with Ordered. A gain of at least 0.020 and a positive difference in both wells counts as material for that comparison. Report every time, without replacing the primary curve with another model.

## Keep family composition and tracking in view

Keep the fitted models fixed. In a first sensitivity, give each time-zero family one vote by averaging measured and predicted ranks within its scored descendants at the cutoff. In a second, hold both population and target fixed. Use time-zero families with an eligible live descendant at every cutoff and at least one registered final descendant. Average forecast ranks among **all** currently eligible cells in each of these families, including cells without later matches. Compare with that same family’s average terminal marker rank at every cutoff. This restriction is for evaluation only.

Finally, repeat the current-cell comparison using only terminal descendants connected to the cutoff by consecutive observed frames. Show losses of coverage even when the score becomes inconclusive. These controls cannot undo errors in the underlying retrospective tracking or create independent experiments. The held-out date has only two wells.
