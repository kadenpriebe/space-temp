# What if we train for the choice itself?

In [two directions across dates](night-reverse.md), more schedules improved the ranking of individual cells than the yield of three follow-up slots per field. So far the model learned from only cells with a measurable final stain. It could recommend a family that subsequently disappeared. Here we train on **all eligible families**, including failures, and predict the exact outcome of spending one slot.

## Hold the decision fixed

Use both Teague dates separately as training sources. At hour 24, form families within a field using the observed starting ancestor. For each family average the live input ranks from its eligible members. Append the within-field percentile rank of its number of eligible members. The model receives the [same tracking, current image and direct visit features](night-reverse-plan.md). Remove no family for lack of follow-up.

A training hit requires the mean ISL1 percentile across members with registered descendants to be at least 0.75. Use the same descendant averaging and rank denominator as before. Give a family with no outcome a zero. Fit the same mixed kernel and penalty of 0.001 with equal weight for each training field, now to a 0 or 1 label per family. Use model outputs solely for ordering. Fit two additional targets on the same inputs as controls. One is an indicator of obtaining any outcome. The other is the continuous ISL1 percentile with zero for no outcome.

## Select a schedule on the source date alone

Train once for each choice of four earlier reporter visits from the two-hour grid of 0 through 22 hours, plus a current image at hour 24. Score the primary binary target by leaving out one source field at a time in 2021 or one whole well at a time in 2022. Select three distinct families in each validation field. Maximize the total number of hits. Break schedule ties by lower total squared prediction error across the validation families, then earlier schedules in lexicographic order. Use the same seeded family tie order as the [original choices](night-slots-fit.md).

Refit on the whole source date. Lock forward predictions, ranked family fingerprints, training results and choices before scoring the other date. Each model has access only to its own source labels during fitting. Both dates are familiar. Changing the training target cannot convert them into new validation data.

## Ask two different questions

1. **Do earlier visits buy useful slots under the new model?** Compare the source-selected schedule with the current image and the last 40 minutes, each trained to predict a hit. Require at least two extra hits on each date over each control and no loss in any field. Keep three slots per field, regardless of lost outcomes.
2. **Did changing the learning problem help?** Compare with the original cell regression using exactly those source-selected visits. Require at least two extra hits per date and no field loss. This changes aggregation, family size input and training target together. The continuous and availability controls isolate some of those effects.

Report results for a fixed six-hour interval as well. Repeat the decision checks under uninterrupted follow-up and when every eligible member needs a registered descendant, keeping all choices unchanged. The original cell model counts will be rechecked against its published results. Report how many of all 495 schedules improve under each rule without replacing the selected times. There is no claim of an optimal schedule. The original [three benchmark goals](night-plan.md) remain separate.
