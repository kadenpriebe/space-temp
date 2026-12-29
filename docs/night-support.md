# Distance flagged bad corrections on all ten additional movies

**The new rule reduced forecast error on each of the ten extra organoid movies compared with the old geometry correction. A simple average of two readings still beat it on eight.** When we held out one original movie at a time, the new rule raised the mean error in each of the three movies. It missed the [original target](night-plan.md).

The model starts with average brightness at hours 0 and 4. It learns an adjustment for imaging depth and change in distance to the nearest measured position. For tracks far from the training examples in those two measurements, the [new rule](https://github.com/kadenpriebe/space-temp/commit/3137885f1238332eae5f2dd6e5b4ef791d8c56bb) shrinks the adjustment toward zero. All tracks get a forecast. These recordings were already familiar.

## Where did it help?

Mean absolute error at hour 8, in units of the hour 4 median. Lower is better. Movies have equal weight in the two original tests. Additional recordings use [equal weight per filename prefix](night-weighting.md).

| Forecast | By movie | By date | Additional ablation | WKS220 |
| --- | ---: | ---: | ---: | ---: |
| Current reading | 0.19283 | 0.19283 | 0.19181 | **0.41621** |
| Mean of two readings | 0.15292 | 0.15292 | **0.18186** | 0.42501 |
| Original nonlinear correction | **0.14289** | 0.14404 | 0.21500 | 0.42489 |
| **Reduce correction by distance** | 0.14557 | 0.14453 | 0.20621 | 0.41927 |
| Same weight across the movie | 0.14369 | 0.14282 | 0.21272 | 0.42394 |
| Move weights to the next track | 0.15026 | 0.15608 | 0.21451 | 0.42487 |
| Turn correction off past the cutoff | 0.14731 | **0.14213** | 0.20519 | 0.41936 |

On the ten extra recordings, the distance rule reduced the correction for 15 of 153 eligible tracks and 14 of 126 with outcomes. Compared with the full correction, movie-level gains ranged from 0.000013 to 0.01889. Some were tiny. Using one weight for the whole movie also lost to the individual rule in all ten. This says where the earlier model failed on familiar recordings. It leaves open whether the cause was imaging, tracking or biology.

The original movie split reduced 11 of 112 corrections and six of 56 with outcomes. The date split reduced 18 and 11 respectively. The original limits were 0.14148 and 0.15135. Only the date check passed. WKS220 reduced three of 91 corrections and two of 76 with outcomes. The new rule beat averaging on only one of seven WKS220 movies, despite its lower mean.

## Reproduce

Follow the [input guide](night-benchmarks.md), then run from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m space_temp.night_support --training data/tracks --data data/perturbations
diff -r results/night/support runs/night/support
python -m unittest discover -s tests -p test_night_support.py
```

[Plan](night-support-plan.md) · [Code](../src/space_temp/night_support.py) · [Tests](../tests/test_night_support.py) · [Decisions](../results/night/support/decision.csv) · [Averages](../results/night/support/summary.csv) · [Effect by movie](../results/night/support/folds.csv) · [How many tracks changed](../results/night/support/weights.csv)
