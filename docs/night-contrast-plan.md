# Does geometry tell us which cells will change within a movie?

The [original nonlinear forecast](night-curvature.md) helped in three organoid movies but failed on ten more. The [later forecast](night-return.md) found that an entire recording could shift together. Imaging depth may help explain which cells within a movie differ even when an overall shift fails to transfer.

## Prediction fixed before the contrast test

Keep the [first benchmark](night-plan.md), three original movies, hour 4 cutoff, hour 8 outcome and the 56 scored tracks. Evaluate the same model on ten additional recordings and WKS220. No other time windows enter training. These recordings have informed model design.

Start from the average of the first and current readings. Reuse the [nine geometry kernels](night-curvature-plan.md), training-only feature scaling, equal training movie weights and penalty. For each kernel, subtract each training movie's mean feature vector from its training cells in the feature space of the kernel. Subtract each training movie's mean signed error from the response. At prediction time subtract the mean feature vector over **every eligible cell at cutoff in the test movie**, including any later lost. Fit and apply ridge corrections in these centered spaces. Average all nine corrections equally and add to the two-reading average.

This model preserves the average prediction among all eligible cells in the test movie. It may change the average among cells with later measurements. A control centers only the test corrections of the original model. Another uses only the mean test correction from that model. Shuffle training errors within movie for a final control. Recover the original model and the two-reading average for every split.

## Decide separately on errors and differences

- **Original goal.** Keep mean absolute error at most 0.14148 by movie and 0.15135 by recording date. Evaluate both with equal movie weights on the original cohort.
- **Differences.** For every pair of retained cells in the same movie, take the absolute error of the predicted difference in their final brightness. This cancels an additive drift shared by both. Average over all pairs in a movie. Exclude movies with fewer than two outcomes from this metric only. Require 5% lower average error than both the original nonlinear forecast and the unadjusted two-reading average on the original by-movie split **and** the extra ablation movies by filename prefix. Require an improvement over shuffled training errors on both. Keep WKS220 separate.

The pair errors share cells, and no independent data enter this comparison. The second test probes a possible explanation for a gain. It cannot substitute for the original goal.
