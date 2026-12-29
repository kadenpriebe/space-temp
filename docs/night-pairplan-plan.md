# Can an adaptive site choice settle which spot ranks higher?

The [previous feedback policy](night-boundary.md) used bins to identify locations with similar predicted protein levels. It did little better than planning all measurements in advance. A measurement could help if the order of two spots is uncertain **and** their responses to the measurement differ. We will test this idea directly.

## Same data and predictor

Use the [original goal](night-plan.md) with the two donors, same 22 RNA measurements, frozen reference maps, eight protein estimates, candidate pools of 320 and five shared starting sites. Add ten measurements one at a time. Keep the same half-strength correction with the [mixed kernel](night-learn-plan.md). Permit the same full RNA and position information, including locations we want to predict. Never inspect a protein at a scoring spot while choosing sites or predicting. Evaluate the original 32 masks and 128 additional masks starting at seed 314000003 for each section and hidden-location pattern.

## Spend a reading on an uncertain ordering

1. Sample 2,048 pairs of distinct target spots uniformly with replacement before acquiring anything. Fix them across methods in that mask. Use the same mixed kernel for the pairwise decisions and the prediction.
2. After each reading, condition on the acquired sites, using the same diagonal noise of 0.25 as the predictor. For each pair, calculate the conditional variance **V** of their difference, including 0.25 observation noise at each target. Also compute the covariance **C** of that difference with the next possible reading. These quantities depend on positions and RNA only.
3. For each protein use the current prediction gap **g** in centered rank units. Give the pair weight exp(−g² / (0.125² V)) / V averaged across the eight proteins. The scale 0.125 assumes a residual scale of 0.25 attenuated by the half correction. This is a working assumption. The weight approximates squared sensitivity of a normal probability of correct ordering to a change in the gap.
4. Sum the weights times C² over pairs. Divide by the predictive variance of the candidate reading including 0.25 noise. Acquire the highest scoring available site and update all predictions and covariances. The score approximates the benefit of a reading under this kernel. The actual protein errors need not follow this model.

## Controls and decision

**Feedback** uses estimates corrected by the observed proteins when computing gaps. **Fixed** uses the original reference gaps with exactly the same covariance updates. **Shuffled** uses wrongly assigned measured errors for choosing sites only. Preserve target variance coverage, general mixed coverage, RNA coverage and random sampling from the earlier comparison.

Require gains of 0.010 over both RNA coverage with the same predictor and the original RNA baseline on each original task. Require positive gains in all four comparisons on the additional masks. Separately require 0.002 over Fixed, Shuffled and target variance coverage in each mask type and both sets for evidence specifically about feedback. Preserve the donor-balanced mean of marker correlations and report the number of shared choices. No control can replace Feedback.
