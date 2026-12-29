# Can graph disagreement tell us where to trust a simpler map?

The [graph model](night-range.md) did worse than the [stack](night-stack.md) overall, but improved on the original reference when we averaged their ranks. A graph prediction may be less useful where several fits disagree about the same spot. We will test this idea using the existing 22-gene inputs. All development sections and previous results are familiar.

## Freeze the rule

1. Rebuild the stack trained on the opposite donor. Verify the saved ordering for all three sections. Refit the five graph settings chosen per donor by [source scores](../results/night/range/grid.csv), with all three original initializations. Check the original graph and stacked scores. Use no target protein values to choose weights.
2. In each section and marker, compute the standard deviation of the five graph predictions at each spot after averaging initializations within setting. Convert these disagreements into percentile ranks within that section and marker.
3. Combine the stack rank and the graph ensemble rank. The graph weight decreases linearly from 0.75 near the lowest disagreement to 0.25 near the highest. Give the stack the remaining weight. Take midranks for ties. This is the primary rule.
4. Compare with constant half weights, the reverse rule, a common shuffle of spot weights within each section using seed 1051 and a stack-only map. Report local scores after removing tile averages. Report error by disagreement quartile. Disagreement can track the true signal range or a shared error, so we also compare relative errors against the stack within quartile.

Only the primary rule is eligible for the [original goal](night-plan.md) of 0.72107289 overall and improved donor medians. A separate claim that varying weights helps requires a gain of at least 0.002 over the equal blend and shuffled rule and positive gains over both for both donors. Preserve the full negative result if either test fails.
