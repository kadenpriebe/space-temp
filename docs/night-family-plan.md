# Can we predict which branch of a cell family will have the stronger stain?

The hour 24 [human stem-cell forecast](night-visit.md) ranks future protein measurements across each field. Most of that skill could come from telling families apart. Suppose two cells share the same starting ancestor. Can their individual SMAD4 histories help order the protein levels of their descendants?

We counted 87 families with at least two eligible cells at the cutoff in six test fields. We have seen the overall endpoint scores and the earlier reassignment experiment. The following comparison reuses existing forecast fingerprints. There is no new training or selection.

## Fixed comparison

1. Rebuild and check the 288 [locked predictions](night-swap-fit.md) before looking up outcomes. Use Tracking, Current, the dense Ordered history, Selected five and the local substitute for each history. Keep the same mixed model at penalty 0.001 throughout. Ordered is the primary model.
2. Group eligible cells within each field by their earliest observed ancestor. A pair can include cousins or more distant relatives. These labels cannot establish genetic identity.
3. For each pair with measurable descendants on both sides, ask which side has the larger average terminal rank for ISL1, SOX2 and NANOG separately. Score agreement with the measured order as one, reversal as zero and an exact prediction tie as half. Drop true ties for the corresponding marker. Count missing pairs separately.
4. Average pairs within each family, then families within each well, then give each well and protein equal weight. This keeps large families from dominating. Compute a separate comparison **between** families by averaging the prediction and outcome over each family's scored cells and comparing pairs of those means within the same field. Average between-family comparisons by field within well, then by well and protein.
5. Keep the original endpoint for the main analysis. Repeat using only uninterrupted paths to registered descendants. Also show what happens when omitting a field, pooling all pairs equally and giving each field equal weight. Report every well and protein. Do not treat pairs or related cells as independent replicates.

## Decision

Require a minimum of 10 informative families per well for every marker, at least 55% within-family accuracy for Ordered, and gains of at least three percentage points over both Current and the local history substitute. Require those gains to have positive direction in both wells and for at least two of three proteins. Require both gains to stay positive after every single-field omission to call the direction stable. Apply these checks separately to the five-reading comparison and to uninterrupted follow-up. Inadequate coverage makes the comparison inconclusive even if the point estimates look promising.

This question concerns differences among surviving descendant groups. It cannot prove that signaling caused a change in fate or override the original model goals.
