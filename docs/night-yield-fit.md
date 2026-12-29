# Fit the model to all eligible families

The [training plan](night-yield-plan.md) changes the unit of prediction. Each family gets one row. We give the model the average of its members' live features and the relative size of the family. We ask which families will yield a usable high-ISL1 measurement. Families that lost every outcome have a label of zero. Previous models trained only on cells with outcomes.

| Training date | Families | No outcome | Hits in pool | Best validation count | Selected earlier hours |
| --- | ---: | ---: | ---: | ---: | --- |
| 2021 | 289 | 100 | 41 | 6 / 12 | 4, 6, 16, 20 |
| 2022 | 146 | 29 | 30 | 9 / 18 | 4, 14, 16, 22 |

Hour 24 is always included. These are **training** results from choosing among 495 schedules on each date. We withheld one field at a time in 2021 and one well at a time in 2022. Two 2021 schedules tied for most hits, so we used the smaller sum of squared errors. The other date had a unique training winner. Validation scores can be optimistic after this much selection.

The [locked forecasts](../results/night/yield/forecasts.csv) cover 994 combinations of test date and schedule, including Current and Burst. Each row fingerprints three kinds of forecasts and the corresponding family lists. The additional controls learn whether any outcome is available and the stain percentile with missing values set to zero. Each direction only uses the other date's labels for fitting. Both dates have been studied before.

## Reproduce

After the [Teague input setup](night-teague.md), run

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m space_temp.night_yield --data data/teague
diff -r results/night/yield runs/night/yield
```

[Code](../src/space_temp/night_yield.py) · [Tests](../tests/test_night_yield.py) · [All training folds combined](../results/night/yield/training.csv) · [Selected schedules](../results/night/yield/selection.csv)
