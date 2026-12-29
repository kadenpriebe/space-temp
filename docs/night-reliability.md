# Do the frames around each reading improve the forecast?

**No benefit on these movies.** We tried to reduce measurement noise by blending each reading with its two nearest frames, correcting shared brightness shifts and downweighting unusual sampled volumes. The forecast missed both original thresholds. It also fell short on the additional movies.

The [plan](night-reliability-plan.md) kept the same three training recordings, hour 4 cutoff and hour 8 target. We forecast all 112 eligible tracks before scoring the 56 that could be followed to the target. Each test movie has equal weight in both original comparisons. Lower mean absolute error is better. The unit is the median brightness at hour 4 in each movie.

## What changed on the original movies?

| Forecast | Hold out movie | Hold out date |
| --- | ---: | ---: |
| Carry the current reading forward | 0.19283 | 0.19283 |
| Average hours 0 and 4 | 0.15292 | 0.15292 |
| Average hours 0 and 4, then correct for geometry | 0.14471 | 0.14674 |
| Blend nearby frames, then correct for geometry | 0.16526 | 0.16976 |
| Also correct shared brightness shifts | 0.16796 | 0.17270 |
| Use sampled volume weighting alone with the nearby frames and geometry | 0.16529 | 0.16999 |
| **Primary, both adjustments with nearby frames and geometry** | **0.16786** | **0.17283** |
| Both adjustments without geometry | 0.16989 | 0.16989 |
| Primary with middle frames replacing the four nearby frames | 0.16133 | 0.16696 |
| Required maximum | 0.14148 | 0.15135 |

The primary forecast lost to the two-reading geometry model in **all three movies**. The two models use the same regression on depth and changing distance to the nearest measured position. The primary model estimates each endpoint from three frames. Each regression is refitted to correct errors around its own estimate.

Removing the shared shift adjustment helped in both splits. Volume weighting made less than 0.0002 difference either way with shift correction on. Replacing the nearby frames with frames closer to hour 2 improved the primary result, weakening the idea that sampling near each endpoint helps in particular.

## What changed on the additional movies?

Fit on all three original movies and keep those regression coefficients fixed. Compute frame adjustments from the available history of each additional movie. These are exploratory tests on recordings from the same study examined in [earlier work](night-holdout.md).

| Evaluation | Scored / eligible | Current | Two readings | Two readings with geometry | Primary |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ten ablation movies, by prefix | 126 / 153 | 0.19181 | 0.18186 | 0.21095 | 0.21531 |
| Same ten, by recording date | 126 / 153 | 0.19032 | 0.18121 | 0.21229 | 0.21573 |
| Same ten, by retained track | 126 / 153 | 0.17286 | 0.18677 | 0.22117 | 0.22270 |
| Ablation alone, by prefix | 67 / 84 | 0.21474 | 0.21286 | 0.23562 | 0.23667 |
| Ablation with palbociclib, by prefix | 59 / 69 | 0.15361 | 0.13020 | 0.16984 | 0.17970 |
| Seven WKS220 movies | 76 / 91 | 0.41621 | 0.42501 | 0.42524 | 0.41658 |

The primary forecast did worse than using only the current reading in every row. In WKS220 it beat the two-reading average but still missed the current reading by 0.00037. These movies share a recording code. The ablation conditions were recorded in different years.

One explanation is that nearby frames have correlated measurement errors. Another is that these adjustments remove real changes. The comparison cannot distinguish those explanations. In particular, the volume assigned by tracking software has no established relationship to measurement precision here. These results concern one fluorescence reporter among cells that remained trackable.

## Reproduce

Use the [original recordings](night-time.md#reproduce) and [additional recordings](night-perturbations.md#reproduce-the-cutoff-audit). The code checks the cutoff roster sizes and reproduces current, average and geometry scores for every evaluation movie before exporting tables.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_reliability --training data/tracks --data data/perturbations --out runs/night/reliability
```

[Code](../src/space_temp/night_reliability.py) · [Tests](../tests/test_night_reliability.py) · [Every comparison](../results/night/reliability/summary.csv) · [Individual movies](../results/night/reliability/folds.csv)
