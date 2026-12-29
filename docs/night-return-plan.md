# Does a tissue's own forecast history help the next time we visit?

The [first organoid experiment](night-holdout.md) predicted an Axin2 reporter at frame 40, about eight hours into each movie. We can use that outcome to make a second, later forecast for the same specimen. **Can we learn a correction that travels forward in one tissue better than a correction learned from other tissues?**

The last tracked frame ranges from 79 to 93 in the three original movies and ten ablation movies. We inspected those lengths to set one common forecast time. We have not scored these late targets. This is a new time interval in familiar movies. It cannot establish transfer to new specimens.

## A second forecast

- Use frame 59 as the cutoff and frame 79 as the target, approximately 11.8 and 15.8 hours. Include all 13 recordings. Keep the original, ablation and ablation with palbociclib groups distinct. Exclude the separate WKS220 experiment.
- At each cutoff, predict for every tracked position with valid brightness 20 frames earlier and now, connected by a unique unbroken track. A cell can enter the late roster even if it was absent from the early roster. Use the [same intensity per volume](night-perturbations.md) and normalize all three values by the median across all valid positions at the corresponding cutoff. A valid reading needs a finite intensity and positive volume. No restrictions on intervening brightness values.
- For practice, pretend we stopped at frames 20, 30 and 39. At each stop, forecast 20 frames forward with the average of the current and 20-frames-earlier brightness. Find the median signed error, actual minus forecast, among tracks with unambiguous follow-up at that time. Each practice outcome is known at frame 59. Windows overlap. They are not independent replicates.
- **Primary forecast.** Add half the average of the three median errors in this movie to the two-reading average for the new forecast. Shrinking by half limits damage from changes in the direction of drift. Skip empty practice windows and use zero when no practice outcomes exist. This is a common shift, so it cannot change cell ranks.
- **Transfer check.** Make the identical correction using the mean of the other movies' corrections in that condition, excluding the query acquisition date. Group the same-day recordings as in the [weighting check](night-weighting.md). Average within a date before averaging dates. Use zero if the comparison group is empty.

Report the untreated two-reading average, current alone, current with its own half correction, a constant one, full local correction, the opposite half correction, and a correction based only on the latest practice window. Check the previous forecast outcome counts at frame 40 without requiring any new track to have survived since then. Freeze the predictions for all candidates before resolving the outcomes. Report the number of missing or ambiguous targets, including entire movies without scores.

## Decision before fitting

Use mean absolute error, first within movie and then equally across movies. A useful result requires the local half correction to beat **each** of the two-reading average, the current value and the other-date correction by at least 5%. Require each improvement to remain positive when grouping by date or pooling tracked cells, and require a positive improvement over the unadjusted average in every condition. At least two dates must contribute to each condition. Lower coverage or a failed comparison is a miss.

Report the contribution from a shared shift by comparing the median signed errors in practice and at follow-up. Even a pass might reflect persistent optical changes. This is a separate test of specimen-specific calibration and cannot replace any of the [original goals](night-plan.md).
