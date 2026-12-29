# If two cells look alike now, can their histories tell us which will be brighter?

The [opening example](../README.md) imagines two cells whose brightness has converged. One was brighter earlier and one was dimmer. Extrapolating the trends favors the one that rose. Averaging the two measurements favors the one that was brighter earlier. Here we count which prediction matches what happens next.

These are additional analyses of the same [organoid recordings](night-holdout.md) and [embryo reporters](night-spacing-score.md). We know their overall errors. A screen of the organoid inputs alone found 149 potential pairs in the original movies and 87 in the ten additional ablation movies at the primary tolerances below. Each pair is chosen before checking follow-up. We will report empty groups and loss explicitly.

## Form pairs inside each recording

- In each of the three original organoid movies, use brightness at hours 0 and 4 to predict the ordering at hour 8. Repeat on the ten additional ablation movies. Report WKS220 separately. Use the same roster, unit of one movie median at hour 4 and follow-up as the geometry experiments.
- In the 45 test EPIC movies use frames −16 and 0 to predict the ordering at +4. Repeat for +8. Keep the same continuous histories as the [spacing study](night-spacing-plan.md) and the same unit of one interquartile range at frame 0. This is a separate test in a different organism.
- **Primary pairs.** Keep every pair whose current readings differ by at most 0.10 unit and whose initial readings differ by at least 0.20 unit. Include a stricter 0.05 current tolerance, a 0.20 tolerance and a subset of the primary pairs with opposite signs of change. Also make one set of disjoint primary pairs per movie by taking the closest current matches first, breaking ties by input order. Do not replace a pair when follow-up is missing.
- Score a pair only when both follow-up values are available and unequal. Award a half point to tied forecasts. Count agreement for current brightness, the average of initial and current, and linear continuation of the earlier trend by the actual number of forecast frames. Include the simple average of the last five readings as an additional control. Compare matched candidates and scored pairs, including how many distinct cells and movies contribute.

## What counts as evidence?

Report average accuracy over pairs in a movie, then movies equally in the original series, movies per filename prefix and prefixes equally in the additional series, and movies per gene and genes equally in EPIC. Include an alternative giving each pair equal weight. Pairs can share cells. They are not independent replicates.

For each series and lead separately, require the two-reading average to beat the current image by at least **five percentage points** and exceed 55% accuracy on the primary pairs. Require at least three scorable movies and 20 scored pairs. Report how the comparison changes under the other matching rules and with one movie omitted. Also give worst-case bounds on the accuracy difference if every lost pair had an orderable outcome. A win can reflect denoising. It cannot separate biological memory from stable brightness differences or tracking effects.
