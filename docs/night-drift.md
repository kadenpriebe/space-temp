# Does history help tell cells apart?

**The two-reading average helped most in movies with few eligible tracks.** The [original test](night-holdout.md) found a 5.19% drop in brightness error with equal weight per filename prefix. When we asked which of two cells would be brighter, the error rate under the same weighting rose slightly. A shared change in brightness across a movie is one possible explanation for part of the apparent gain.

These exploratory checks followed the [weighting analysis](night-weighting.md). All use the same 126 scored tracks, with 27 more lost after the cutoff. They leave the original decision unchanged.

## Does one correction for the whole movie suffice?

For each cell, compare its hour 4 reading with the average of hours 0 and 4. Call the difference between that average and the hour 4 reading the adjustment. Compute the median adjustment across **all** forecastable cells in each movie, including those later lost. Give each filename prefix equal weight when scoring. Lower mean absolute error (MAE) is better.

| Forecast | MAE |
| --- | ---: |
| Use the hour 4 reading | 0.19181 |
| Add the movie’s median adjustment to every hour 4 reading | 0.20767 |
| Multiply every hour 4 reading by the movie’s median ratio of average to current brightness | 0.19748 |
| Use the cell’s own average, subtracting the movie’s median adjustment | 0.19148 |
| Use the cell’s own average unchanged | 0.18186 |

Neither shared correction reproduced the gain. Yet removing the shared offset from the individual averages left just **0.17%** improvement. Absolute errors combine nonlinearly, so this difference cannot tell us how much benefit to assign to a particular cause. Instrument drift, shared biological changes and differences in cell composition remain possible.

## Compare two cells in the same movie

Imagine the camera adds the same brightness to every cell. It changes brightness levels but cancels out when we subtract one cell’s reading from another’s. We scored every pair of retained tracks in a movie in two ways.

- **Difference error** is the absolute gap between the predicted and observed brightness differences for a pair. A shared additive offset at either time cancels. A change in scale can still matter.
- **Order error** is the fraction of pairs where the forecast picks the wrong brighter cell. Exclude observed ties and give forecast ties half a mistake. Adding a constant or multiplying all forecasts by a positive factor cannot change the order. The same holds for all target values within a movie.

| Movie weighting | Difference error, current | Difference error, average | Reduction | Order error, current | Order error, average |
| --- | ---: | ---: | ---: | ---: | ---: |
| Equal per prefix | 0.23127 | 0.22278 | +3.67% | 19.61% | 19.85% |
| Equal per date | 0.23046 | 0.22323 | +3.14% | 19.38% | 19.01% |
| Equal per movie | 0.22916 | 0.22501 | +1.81% | 18.44% | 18.58% |
| By number of retained tracks | 0.21844 | 0.22831 | −4.52% | 16.07% | 16.63% |

The direction depends on the movies given more influence. Omitting `rnd432`, with three retained cells, reverses the prefix-weighted difference result to **2.24% worse**. The 926 pairs share cells. We average them within each movie before weighting movies, and cannot treat them as independent replicates.

The four movies with palbociclib are a useful lead. Their difference error fell 9.75% under prefix weighting and 2.63% under retained-track weighting. Both order comparisons improved too. The conditions were recorded in different years, so the contrast cannot establish a treatment effect.

## Does track loss explain the reversal?

Weight each movie’s MAE by the number of tracks eligible at hour 4, before we know which tracks survive. The two-reading forecast already does **7.93% worse**. Weighting by the number still measurable at hour 8 gives **8.05% worse**. The reversal therefore needs no change in weights due to follow-up. Both calculations still score only retained cells. Selective loss within a movie remains unresolved.

| Movie characteristic | Rank correlation with MAE gain | Range after omitting one movie |
| --- | ---: | ---: |
| Tracks eligible at hour 4 | −0.632 | −0.762 to −0.527 |
| Tracks retained at hour 8 | −0.500 | −0.644 to −0.353 |
| Fraction retained | −0.134 | −0.293 to +0.109 |

Gain is the current-reading MAE minus the two-reading MAE. These Spearman correlations describe ten movies with seven recording dates. Track counts may reflect tracking conditions or sample differences. They do not identify a biological cause.

## Reproduce

Use the [original data setup and forecast fingerprints](night-freeze.md). The script verifies the fixed predictions and checks the scored counts and both original errors for every movie before writing aggregate tables.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_drift --training data/tracks --data data/perturbations --out runs/night/drift
```

[Code](../src/space_temp/night_drift.py) · [Tests](../tests/test_night_drift.py) · [Movie results](../results/night/drift/movies.csv) · [Comparisons and omissions](../results/night/drift/summary.csv) · [Track count associations](../results/night/drift/associations.csv)
