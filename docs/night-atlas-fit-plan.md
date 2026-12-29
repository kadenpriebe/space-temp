# How we choose the embryo forecasting model

The [split](night-catalog.md) reserves 30 genes. Here we fix the search and controls before any model fitting. Each model predicts a correction to a nucleus's current signal. All losses and headline comparisons use units of the recording's current interquartile range. Later outcomes from the reserved genes stay outside training and selection.

## What the search can choose

- Carry forward the latest reading, or average the first and latest readings when both are visible.
- Linear ridge with four penalties on standardized frame features. Add a constant and leave it unpenalized.
- A feedforward network that reads the frames in order, a gated recurrent unit, a network that reads the current features and their mean and standard deviation over time, or a learned filter. The filter learns a weighted mean over measurements of the same cell plus a correction. Its nonnegative weights sum to one. It does not use the sampling order except for the identity of the current reading.
- Test 32 and 64 hidden units with each network. Fit each with smooth absolute loss at transition widths 0.1 and 1.0. Average the predictions from three fixed initializations. Save scores at 100, 300, 800 and 1,600 updates.

Run the same search separately with the five [input sets](night-atlas-plan.md). The filter has only one reading to weight on the snapshot task. The two order-invariant networks should be insensitive to scrambling apart from numerical effects. Scramble the three middle frames jointly for all cells within each movie using a deterministic permutation other than the original sequence. The order-aware networks also get a chance to learn on scrambled data.

## Selection and evaluation

Use every continuously named development track with a finite target four frames ahead. Give equal weight to each gene, each available movie within gene and each retained cell within movie. A movie without any eligible targets cannot contribute to training or evaluation. Record its exclusion. Keep every reserved forecast, including those that will be lost. If an entire reserved gene is unscorable the primary claim will remain inconclusive.

Use four development folds with [exposure exclusions](night-catalog.md). Rank candidates by the pooled average of held-out gene errors, giving every development gene equal weight even when folds differ in size. Break exact ties in the order above, then by smaller width, smaller loss transition and earlier checkpoint. Retrain the winning configuration for each input set on all eligible development recordings. Also lock the best linear and neural alternatives, the first-and-latest average and the simple carry-forward predictions. Extras are diagnostic. Only the five selected models enter the [decision criteria](night-atlas-plan.md).

Training windows, seeds and checkpoints are not additional biological replicates. We will separate the technical value of repeated readings from the claim that sequence order, spatial context or more frequent measurements matter.

## Diagnostic added during development, before releasing any reserved outcomes

One fixed additional comparator averages all five signals equally. It has no fitted parameters. A series of noisy readings can improve an estimate even when the true signal is constant. We therefore want to know how much the selected model adds over this simple average. It cannot enter the model search or change the original pass criteria.

We will also summarize sensitivity to omitting one gene at a time, the small number of shared dates, recording era, fusion type, number of recordings per gene, signal scale and follow-up. The reserved set has only four genes represented by protein fusions. Seventeen genes have only a single recording. These are limits on how broadly to interpret a positive result.
