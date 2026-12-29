# Can a few unusual measurements distort the organoid forecast?

## Decision rule fixed before running the new four-hour fits

The primary forecast is **robust_blend**. Start with the average of the first and current fluorescence readings and learn an additive correction. Average four equally weighted corrections, with two feature sets crossed with two strengths of downweighting. There is no choice among these fits based on held-out scores.

- **Geometry** uses mean imaging depth over frames 0 through 20 and change in nearest-position distance between frames 0 and 20. **Geometry with brightness** adds current minus initial brightness and the mean of frames 1 through 19 minus the average of frames 0 and 20.
- Standardize each input on the training records, giving every training movie equal total weight. Fit ridge regression with penalty 0.5 on all coefficients including the intercept and weights summing to one. Fit 12 times, reducing the influence of large absolute prediction errors after each fit by multiplying the original weight by the smaller of 1 or a cutoff divided by the absolute error. Renormalize to the same total weight per movie after each update. The cutoffs are 0.5 or 1.35 times the training median absolute deviation of the uncorrected forecast errors multiplied by 1.4826. Use a minimum cutoff of 0.0000001.
- Score mean absolute error with each held-out movie weighted equally. Repeat with all training movies from the held-out movie's acquisition date removed. The primary rule must reach **0.14148 or lower** by movie and **0.15135 or lower** by date. The original score to beat by 5% is 0.14893. The target, scaling, 56 complete tracks and three movies match the [original search](search-time.md).
- Controls are the original selection of four families, last reading, two-reading average, ordinary geometry, ordinary and robust versions of each new component and their averages, plus a sparse robust blend using only endpoints, endpoint mean depth, spacing change and optionally brightness change. These controls cannot replace the primary forecast.

The choice reflects the earlier four-hour study and an exploratory two-hour check on the same three movies using only frames 0 through 20. The shorter task used frames 0 through 10 to forecast frame 20. Changes in brightness, deviations from the endpoint average and downweighting unusual errors looked promising there. This is a development study on familiar recordings with only two dates. The rule must be tested separately on new movies.

## Results

**Downweighting large errors missed the movie target.** It passed the date check. We keep the original comparison intact. No four-hour score from this experiment was used to pick another primary rule.

| Forecast | Held-out movie | Held-out date |
| --- | ---: | ---: |
| Keep hour 4 unchanged | 0.19283 | 0.19283 |
| Average hours 0 and 4 | 0.15292 | 0.15292 |
| Original selection of four families | 0.14893 | 0.15135 |
| Original six geometry corrections averaged | 0.14538 | 0.14505 |
| Ordinary geometry correction, penalty 0.5 | 0.14471 | 0.14674 |
| Ordinary blend with the same features as the primary | 0.14652 | 0.14821 |
| Robust geometry alone | 0.14957 | 0.14662 |
| Robust geometry with brightness | 0.15122 | 0.14899 |
| Robust blend with only hours 0 and 4 | 0.15137 | 0.14896 |
| **Primary robust blend with all 21 frames** | **0.15035** | **0.14673** |

All values are mean absolute errors in units of the movie's median brightness at hour 4. Lower is better. The movie split holds out one recording. The date check removes both December recordings together when testing either of them. With only one November recording, its test is identical in both splits.

Against the original selection of four families, the robust blend improved two movie tests by 0.00009 and 0.00478. It lost 0.00915 on the third. Compared with the ordinary blend, reducing the influence of unusual errors hurt on the movie split and helped on the date split. Any apparent benefit of the extra frames is small here. A sparse acquisition might also make it harder to recover the tracks.

Only 56 of 170 positions seen at the forecast cutoff had the complete tracks required by the original study. Future availability affects which tracks enter the test. The method predicts reporter brightness, which can also vary with imaging conditions. A model that uses depth could be compensating for an optical effect.

## Reproduce

After [installation](../README.md#run-the-experiments) run these commands.

```sh
python -m space_temp.temporal.get_tracks --out data/tracks
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_time --data data/tracks --out runs/night/time
```

[Source and frozen forecast function](../src/space_temp/night_time.py) · [Results by movie](../results/night/time/folds.csv) · [All controls](../results/night/time/summary.csv) · [Tests](../tests/test_night_time.py)
