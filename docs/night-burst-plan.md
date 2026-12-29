# Would five images just before the decision do as well?

A [three-slot exercise](night-slots-plan.md) suggested a small advantage from using spaced readings in human stem cells. The extra four images might help by averaging out measurement noise. We can check whether a brief burst right before the cutoff gives similar predictions. No true replicate images at the same instant are available.

## Equal number of reporter images

Fix the [hour 24 model](night-visit-plan.md), training date, two test wells, 288 eligible cells, 146 families, tracking and three available slots per field. Use the earlier shared mixed kernel with penalty 0.001. Keep all model choices fixed. The current SMAD4 image and neighborhood are available to both schedules. Compare two sets of four earlier reporter observations.

- **Spaced.** Hours 2, 14, 16 and 20 from the existing schedule search.
- **Burst.** The last four frames, 40, 30, 20 and 10 minutes before hour 24.

The **primary comparison** uses the four earlier signal measurements directly in time order, with no interpolation, because a burst cannot describe the first 23 hours of signaling. Fill missing values at each scheduled frame from available cells in the same field, then rank as in the previous study. Train a separate model on the same date for each schedule. Also compare both schedules using the [earlier five interpolated summaries](night-visit.md). Holding a burst constant for most of the day makes this comparison less informative.

Check the original direct and interpolated forecasts for Spaced and verify that erasing all unscheduled earlier reporter values does not alter inputs. Include the 32 earlier random schedules with their published fingerprints as a timing comparison using interpolated summaries. Keep every setting and random draw. Publish all predictions and choice fingerprints before computing yields.

## Decision rule

Keep the [same ISL1 definition](night-slots-plan.md). Count a missing outcome as no useful observation and keep the lost slot in the denominator. Require at least two extra hits across 18 slots with Spaced versus Burst and versus Current, with no loss against either in either well. Report the comparison with uninterrupted tracking, each field omission and the stricter threshold of 0.85. Also score the average rank correlations across three stains on the usual retained cohort separately. A lead for ranking requires at least 0.030 higher correlation than both alternatives and positive gains in both wells.

The timing is exploratory on one familiar test date. A later decision may allow a simpler assay. We cannot determine optical damage, independence of burst errors or costs from these records.
