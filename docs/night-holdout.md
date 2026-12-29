# Does a second reading help on new organoid movies?

**The two-reading average narrowly cleared the planned threshold. The conclusion depends on how we group the recordings.** Ten additional movies gave 5.19% less error when we used the first and current reading instead of the current reading alone. Grouping the same movies by date gave 4.79%. Half the movies improved. [Giving each scored track equal weight](night-weighting.md) reversed the result, with **8.05% more error** for two readings.

We [recorded the decision rule](night-plan.md), prepared the [cutoff-only inputs](night-perturbations.md), and [committed the prediction fingerprints](night-freeze.md) before using later outcomes. These recordings come from different conditions in the same study. They do not replicate across laboratories.

## How strong is the result?

Predict the brightness of the Axin2 reporter at about hour 8. Time is measured from the start of recording. Lower mean absolute error is better. Each error is scaled to the movie's median brightness at hour 4.

| Comparison | Movies improved | Current only | Average of hours 0 and 4 | Relative reduction |
| --- | ---: | ---: | ---: | ---: |
| Primary, eight filename groups | 5 of 10 | 0.19181 | 0.18186 | **5.19%** |
| Same recordings, seven date groups | 5 of 10 | 0.19032 | 0.18121 | **4.79%** |
| Equal weight per movie | 5 of 10 | 0.18472 | 0.18364 | 0.59% |
| Equal weight per scored track | 5 of 10 | 0.17286 | 0.18677 | −8.05% |
| Ablation alone | 2 of 6 | 0.21474 | 0.21286 | 0.88% |
| Ablation with palbociclib | 3 of 4 | 0.15361 | 0.13020 | 15.24% |
| Separate WKS220 series | 3 of 7 | 0.41621 | 0.42501 | −2.11% |

The original rule required at least a 5% drop in the first row and some improvement in each ablation group. Most of the gain came from the second condition. The conditions were recorded in different years and we cannot attribute the difference to a treatment. The WKS220 series shares a single acquisition code. Two more WKS220 movies lacked usable histories at the cutoff.

For the primary comparison, average errors across tracks in a movie, then across movies for a filename prefix, then across prefixes. We identified a shared date in two differently named groups before looking at later outcomes. The second row combines them. As a further exploratory check, leaving out one prefix at a time gave reductions from **−2.51% to 11.12%**. Dropping rnd384 reversed the average benefit. Under date weighting, the ablation-only result also reversed, to 0.74% more error.

## What the controls add

| Fixed forecast on the ten movies | Mean absolute error |
| --- | ---: |
| Average the cell's own first and current readings | **0.18186** |
| Average hours 0, 2 and 4 | 0.19084 |
| Use the current reading | 0.19181 |
| Average the three most recent frames | 0.19612 |
| Robust correction with sparse readings | 0.19707 |
| Robust correction with dense readings | 0.20049 |
| Select four models using the original training movies | 0.20173 |
| Geometry correction | 0.21095 |
| Extrapolate half the earlier change | 0.24818 |
| Average current brightness with the cutoff median | 0.25607 |
| Pair with a random first reading from the movie | 0.31351 |
| Use the cutoff median | 0.38454 |

The matched average beat both simple shrinkage and random pairing. Even so, averaging is insensitive to order. Stable differences between cells or measurement noise could make averaging useful. The models trained on three earlier movies failed to improve on carrying the current brightness forward here.

## Which cells are missing?

We made forecasts for 153 tracks in the ten movies. We could score 126. Eleven branched, 15 ended or lacked a link, and one merged. We used exactly the same retained tracks for every method. The seven WKS220 movies retained 76 of 91 additional forecasts.

Giving each missing outcome the most favorable or unfavorable possible error difference yields an overall gain between **−0.03937 and +0.05163** in absolute error units. The sign can change. For ablation with palbociclib alone the bounds were +0.00670 to +0.03133. These are [mathematical bounds](night-freeze.md), not confidence intervals. The calculation requires the concept of a future reading to be meaningful for each lost track.

## Reproduce

Run the [data setup and forecast lock](night-freeze.md) first. Use the committed fingerprints when scoring. The script checks every digest before resolving any outcomes.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_holdout --training data/tracks --data data/perturbations --out runs/night/holdout
```

[Scorer](../src/space_temp/night_holdout.py) · [Tests](../tests/test_night_holdout.py) · [Scores per movie and counts](../results/night/holdout/movies.csv) · [All controls and groups](../results/night/holdout/summary.csv)
