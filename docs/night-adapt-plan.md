# Can a movie teach us how to forecast itself?

The [geometry correction](night-curvature.md) missed the original goal narrowly and performed poorly on other recordings. [Matching coordinate distributions](night-relative.md) did not fix this. Here we use the first four hours of the *test recording itself* to practice shorter forecasts. This uses extra measurements throughout the observed interval. All movies are familiar. The procedure is exploratory.

## Turn the observed segment into practice examples

Keep exactly the same hour 4 roster, hour 8 target and units as the [original comparison](night-plan.md). For each movie form three sets of short forecasts. Each has three equally spaced times, the first reading, the forecast cutoff and the answer. Try separations of 4, 7 and 10 frames (48, 84 and 120 minutes). Use every integer start time for which the answer is no later than hour 4. This yields 13, 7 and 1 practice windows respectively.

Use every eligible hour 4 track, regardless of later survival. For each short forecast, scale all brightness measurements by the median among all measured positions at the short cutoff. Measure mean depth from start through that cutoff and the change in nearest-position distance from start to cutoff. Use the average of the two observed brightness readings as the anchor. The training outcome is the later reading minus this anchor. At deployment compute the same features on the full hour 0 through hour 4 interval. The unit of time changes, which is a risk.

## Combine external evidence with local practice

Run the [nine-setting geometry correction](night-curvature-plan.md) separately on each set of practice windows, weighting each window equally. Forecast the hour 8 correction and average the three estimates. This local estimate knows no other movie. It may reuse the test cell's own earlier readings. Practice windows overlap heavily and do not create independent samples.

Also compute the original external nonlinear forecast trained only on permitted source movies. **The primary forecast** combines the two. Give the local estimate 25% weight at every query inside the source range in both coordinates. Outside that box let d be the Euclidean distance to the closest point in the box, measured in training standard deviations with equal weight per movie. Use local weight 1 − 0.75 exp(−d² / 2). This shifts weight away from the original correction where we would be extrapolating. Do not tune any coefficient.

## Stress tests

- Report the practice estimate alone, each short separation separately, a fixed 25% mixture, and replacing practice by the uncorrected two-reading mean with the same distance weighting.
- Shuffle the short-forecast errors across tracks within each window with the existing fixed seed. Compare a mixture using this control. Also leave each query track's own practice data out in turn, keeping its measured geometry for prediction. With only one eligible track use zero local correction for this check.
- Require MAE at most 0.14148 and 0.15135 by held-out movie and date on the three original movies. Evaluate the ten extra movies under prefix, date and retained-track weighting. For transfer the primary rule must beat the external model, the current reading and the two-reading mean under every weighting. Report WKS220 separately.
- To credit local learning, require an improvement over both shuffled practice and simply shrinking the external correction towards zero, in both original splits and all three extra weightings. No ablation can replace the primary rule. Record every movie and how strongly its predictions relied on practice.
