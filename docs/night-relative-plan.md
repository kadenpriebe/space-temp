# Can a forecast travel across microscopes and fields of view?

The [nonlinear correction](night-curvature.md) helped on the original three movies and hurt on additional movies. The same depth can mean a different position in a different image stack. A very large change in estimated neighbor spacing may also be outside the range on which the correction was learned. We have seen outcomes from all these movies already. This is a development experiment.

## Keep the forecast task fixed

Use the [same populations](night-reliability.md) and predict fluorescence at hour 8 from information through hour 4. Keep the original two-reading average as the starting point. Each of the three original movies gets one vote. Test on an unseen movie and again on an unseen recording date. Separately train on all three and test on ten additional ablation movies, then on the seven scorable WKS220 movies as their own group.

## A relative coordinate system

- Define a track's depth as the mean of its 21 observed depths. Define its spacing change as its nearest-position distance at hour 4 minus the distance at hour 0.
- Before considering outcomes, use **all eligible tracks** in a movie, including those later lost. Convert each coordinate to a rank within the movie. Use average ranks for ties. Subtract 0.5 from the rank, divide by the number of eligible tracks, and apply the standard normal quantile function. This transformation makes absolute units and extreme distances less influential. It needs other observed cells in the field.
- Fit the same [nine nonlinear corrections](night-curvature-plan.md) with these two relative coordinates. Average all nine. This relative rule is the only primary model. Keep the same loss, target scale, weights and movie exclusions as before.
- Also try relative depth only with raw spacing, relative spacing only with raw depth, standardizing both by movie mean and population standard deviation, the relative linear rule, the earlier raw nonlinear rule, and the within-movie shuffled residual control. For a separate extrapolation check, cap the two raw coordinate values at their respective training ranges before applying the original nonlinear forecast. No control can substitute for the primary result.

## What would count as success?

Keep the original MAE thresholds of 0.14148 by movie and 0.15135 by date. A distinct transfer claim requires improvement over **both** raw nonlinear and the unadjusted average on all three weightings of the ten additional movies, by prefix, by date and by retained track. Report whether the current reading alone remains better in any weighting. Report WKS220 separately. Neither result can establish transfer to a new study.
