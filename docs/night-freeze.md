# Freeze the predictions before reading hour 8

At the four-hour cutoff, the [additional recordings](night-perturbations.md) provide 244 usable tracks in 17 movies. We generated all forecasts for those tracks and committed a [fingerprint for each movie](../results/night/frozen/predictions.csv) before resolving which tracks reached the target. Forecasts use time since recording onset. For the ablation series, the intervention occurs at different times in the movies.

## Fixed comparisons

The [main decision](night-plan.md) compares the average of hours 0 and 4 with using hour 4 alone. The expected improvement is at least 5% lower mean absolute error across the eight filename groups and a decrease in each of the two ablation conditions. Keep the seven usable WKS220 movies separate as a sensitivity test. The authors' analysis scripts for Figure 3 in the [source archive](https://zenodo.org/records/21320892) use the Axin2 reporter for these conditions too.

We also freeze these secondary controls.

| Forecast | What it tests |
| --- | --- |
| Average at 0, 2 and 4 hours, or the last three frames | Long versus short observation windows |
| Predict the cutoff median of 1, or average the current signal with 1 | Whether shrinking noisy observations toward the center is sufficient |
| Add half the observed change to the current reading | Whether continuing a trend helps more than smoothing |
| Geometry, robust, sparse robust and the original four-model selection | Whether a model fitted to three [earlier movies](night-time.md) transfers across conditions |
| Average the current signal with another starting signal from the same movie | Whether matching a cell to its own history matters |

For the last rule, average absolute errors over every possible starting signal from the forecastable rows in the movie, including the original cell. This equals the expected error under a uniform permutation. Keep the starting signals of cells lost after the cutoff in that pool. The roster and values are fixed before scoring.

## Two safeguards

**Recording groups.** The archive's ablation list assigns the file named `rnd432xy03.aut` to the image `rnd423xy03.tif` from the same date as `rnd423xy01`. Keep all eight filename groups in the primary analysis. Also merge these two groups for a seven-session sensitivity check. Both conditions were recorded in different years, so condition contrasts cannot isolate treatment effects.

**Missing outcomes.** Define the gain as the absolute error of the current reading minus the absolute error of the two-reading forecast. For missing outcomes, the gain must lie between minus and plus the absolute difference between the two predictions, by the triangle inequality. Substitute both limits, average over all forecastable tracks and use the same group weights. This bounds the effect on the mean error difference if missing tracks had a defined future brightness. It cannot assign a unique future to a dividing cell.

## Reproduce

Fetch the [three training recordings](temporal.md) and [additional recordings](night-perturbations.md), then run the following command.

```sh
OPENBLAS_NUM_THREADS=1 python -m space_temp.night_freeze --training data/tracks --data data/perturbations --out runs/night/frozen
```

The [script](../src/space_temp/night_freeze.py) exports only track counts and SHA-256 fingerprints of sorted forecast rows rounded to six decimal places. Full precision is used for scoring. A different numerical environment can change rounding. The [tests](../tests/test_night_freeze.py) check that row order cannot change the digest and that altered forecasts do.
