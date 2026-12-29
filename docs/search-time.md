# Which measurements help predict the organoid signal four hours ahead?

The best quarter of models ranked inside each training split reduced mean absolute error from **0.15753 to 0.14893** relative to averaging three readings. All three movies improved. A promising explanation is geometry. The change in spacing around a tracked position helped more than the brightness of nearby positions.

This is an **exploratory search**. We inspected errors on these same three movies while designing the feature sets, testing smoothing rules, trying shifted training windows and comparing ensemble sizes. The final sweep below reproduces the reported comparisons. Even if each fit and its inner ranking use only training movies, the choice of search space reflects repeated use of the outer scores. There is no untouched replication.

## Reproduce

Install the package as described in the [README](../README.md#run-the-experiments). From the repository root run the following commands.

```sh
python -m space_temp.temporal.get_tracks --out data/tracks
python -m space_temp.sweep_time --data data/tracks --out runs/search/time
```

[Summary scores](../results/search/time/summary.csv) · [Per-movie scores and selected models](../results/search/time/folds.csv) · [Sweep code](../src/space_temp/sweep_time.py)

## The comparison

Use the [original cohort](temporal.md) of 56 complete tracks, with the same normalization and hour 8 target. The input cutoff stays at hour 4. Equal weight goes to each movie, regardless of track count. Lower mean absolute error is better. A second split excludes every training movie sharing the test movie’s recording date. There are only two dates.

| Forecast | Held-out movie | Held-out date |
| --- | ---: | ---: |
| Keep the last reading | 0.19283 | 0.19283 |
| Average the three most recent frames | 0.20664 | 0.20664 |
| Average all 21 frames | 0.17688 | 0.17688 |
| Average hours 0, 2 and 4 | 0.15753 | 0.15753 |
| Original ridge with three readings, depth and mean neighbor distance | 0.15742 | 0.20644 |
| Average just hours 0 and 4 | 0.15292 | 0.15292 |
| Choose the best family in training | 0.15330 | 0.15111 |
| Average the top four families in training | **0.14893** | **0.15135** |

### How model selection works

For each test movie, reserve it before ranking the 16 candidates. Use each remaining movie in turn for validation, fit on the others and rank by the average validation error. Refit on all training movies. The sweep reports the top 1, 2, 4 and 8 averages as well as the unranked average of all 16. When only one training movie remains under the date split, the ranked methods fall back to averaging hours 0 and 4.

The 16 candidates are four simple rules (mean of three spaced readings, two endpoints, dense mean or dense median) and 12 families of corrections to the two-endpoint average. Each family averages six ridge regressions. The regressions predict either a difference or a log ratio to the endpoint average. They penalize all coefficients, including the intercept, at strengths 0.25, 0.5 and 1 with sample weights summing to 1. Standardization uses training data only. The final sweep reports 103 rows per split including individual regressions, baselines, ensembles and a reversal control.

## What did geometry add?

For each track, average its reporter brightness at hours 0 and 4. Then learn a correction using average imaging depth and the change in distance to the nearest other measured position between hours 0 and 4. All distances use physical 3D coordinates. The neighbor can change identity. All observed positions at the relevant time count as potential neighbors, including those missing at hour 8.

| Inputs or control | Held-out movie | Held-out date |
| --- | ---: | ---: |
| Depth only, 21 frames | 0.14993 | 0.15148 |
| Change in spacing only | 0.14963 | 0.14914 |
| Both, depth from hours 0 and 4 | 0.14712 | 0.14419 |
| Both, depth from hours 0, 2 and 4 | 0.14621 | 0.14459 |
| Both, depth from 21 frames | **0.14538** | **0.14505** |
| Also include five neighbors’ mean brightness at hour 4 | 0.15149 | 0.14965 |
| Reverse the sign of the spacing change at test time | 0.16068 | 0.16656 |

Reversing the spacing change worsened error on all three movies. This checks whether the fitted model uses the direction of spacing change. It cannot distinguish a biological effect from tracking quality, optical depth or other imaging artifacts. A separate family also uses relative voxel counts, a measure of the size of the sampled region.

The lowest movie error in the final sweep, **0.14471**, came from one additive geometry correction with penalty 0.5. This is the minimum after comparing candidates on the same movies. The top-four strategy is also exploratory because we compared several ensemble sizes.

Only 56 of 170 positions at the cutoff survive the original complete-track filter, which uses future track availability. These figures describe reporter brightness among those tracks. A decisive test would freeze the model and sampling times, enroll tracks at the cutoff and score new recordings from independent experiments, reporting both prediction error and how many tracks remain measurable.
