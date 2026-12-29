# Does the same change in geometry mean a percentage change in brightness?

The [nonlinear geometry correction](night-curvature.md) adjusts the mean of two readings by adding an amount. If an imaging effect changes the fraction of light collected, a brighter cell may need a larger adjustment. Test a proportional correction on the same movies, with no changes to the [original error thresholds](night-plan.md).

## Frozen before fitting

Use the same three training movies, measurements, permitted features, cutoff, earlier time points, 56 scored tracks, date exclusions, nine kernels and regularization as the original nonlinear fit. Keep the arithmetic mean of hour 0 and 4 readings as the anchor. Define scale as the larger of that anchor or 0.1 in units of the hour 4 median. Report how often the floor applies.

1. **Primary.** Regress the hour 8 error of the anchor divided by the training cell's scale on the same two geometry features. Average the nine predicted fractional corrections. Multiply by the forecast cell's own scale and add it to its anchor. No fit or scale uses an outcome of the held-out movie.
2. **Controls.** Reproduce the unscaled kernel forecast and simple baselines. Replace each scale by its square root in both training and prediction as a sensitivity. Separately use the training scaling alone, the prediction scaling alone and the primary model after shuffling fractional errors within each training movie with seed 5677.
3. **Report without selecting a new model.** To pass, the proportional model must reach mean absolute error of at most 0.14148 by held-out movie and at most 0.15135 by held-out date, weighting movies equally for both scores. A separate transfer check requires lower error than both the latest image and the two-reading average in each of the additional ablation and WKS220 groups with prefix weighting. Report other weightings as sensitivity checks.

These recordings and earlier residual analyses are familiar. This is a development experiment and cannot independently validate either an optical mechanism or a biological process.
