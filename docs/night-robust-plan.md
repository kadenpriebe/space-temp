# Will penalizing large mistakes less heavily help typical cells?

The original organoid [nonlinear correction](night-curvature.md) is trained with squared errors and scored on absolute errors. A few unusual cells can have a large influence on the fitted correction. Test a smoother version of absolute loss on exactly the same training data. The original results and transfer failures are already known. All results are developmental.

## Fixed before fitting

Keep the hour 0 and hour 4 average, geometry features, per-movie weights, correction penalty, input standardization and nine linear plus Gaussian kernels unchanged. Fit each correction with pseudo-Huber loss. Its derivative at residual r is r divided by the square root of 1 plus (r / scale)². The transition scale is the movie-balanced weighted median of absolute training errors of the two-reading average, with a floor of 0.000001. Average all nine predictions. No search over test results.

- Use this median scale for the primary result. Report half and double that scale as sensitivities.
- Check the published squared-error forecasts. Separately keep a constant multiplier on all loss terms equal to the average final robust weight at each kernel. This gives the same total weight to the data while treating unusual cells like all others. Shuffle training errors within movie, with seed 5677, as a second control.
- Require error at most 0.14148 by movie and at most 0.15135 by date on the same 56 scored tracks. For transfer, require a lower error than the two-reading average and Current on each of the additional ablation and WKS220 groups under the original prefix weighting. Also report date and track weighting. No sensitivity can replace the primary model.

Use the [same published baseline and eligibility checks](night-reliability.md) across all forecasts. Only labeled training tracks set the scale. A gain over squared loss that is absent against the constant multiplier could come from shrinking corrections toward zero.
