# Can we tell when a correction will travel?

The [nonlinear geometry correction](night-curvature.md) improved the original organoid movies but made forecasts worse on ten more. A new cell's geometry might be far from anything seen in training. If so, relying more on its two observed brightness readings could protect the forecast. This study reuses familiar data. We will keep it on the development scorecard even if it fails.

## Rule fixed before fitting

Use the same hour 4 roster, hour 8 outcome and complete training tracks as the nonlinear correction. Give each training movie equal weight when standardizing the two geometry features, depth and change in nearest position distance. For each training track, find its third nearest **other** training track in these two dimensions by Euclidean distance. Let R be the 90th percentile of those distances, with a floor of 0.00000001.

For each test track find the distance d to its third nearest training track. Apply the original correction in full when d is at most R. Otherwise multiply the correction by the square of R divided by d, meaning (R/d)². Add the result to the mean of the first and current brightness readings. **This local weighting is the primary rule.** No test cell is excluded.

Keep the original correction, current reading, two-reading mean and linear correction. Compare applying the mean weight of all forecastable tracks in the test movie to every track, rotating the individual weights by one row within the same movie, and switching the correction off entirely beyond R. The mean and rotation controls use every track available at hour 4, including those later lost.

## Decisions

Use the [original thresholds](night-plan.md) on the same three movies. Require mean absolute error no greater than 0.14148 holding out movies and 0.15135 holding out dates.

Separately, check whether the rule reduces the damage on the ten additional ablation movies versus the unmodified correction, and whether it beats both using the two-reading mean and using a movie-wide weight. Average by recording prefix. Test WKS220 separately. Report how many tracks receive less than full weight before and after losing outcomes. A smaller loss than the previous correction alone would still leave the simpler option preferable if it has lower error.
