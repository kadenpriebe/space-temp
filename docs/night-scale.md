# Should brighter cells get larger corrections?

**Scaling the correction to each cell's brightness missed the four-hour forecast goal.** On the three original organoid movies, the proportional correction improved on averaging two readings but lost to the earlier additive correction. On ten additional ablation movies the two-reading average beat the proportional correction in all ten.

## What changed?

The model starts with a cell's average Axin2 reporter brightness at hours 0 and 4. It uses imaging depth and the change in distance to the nearest measured position to predict the error of that average at hour 8. The [earlier model](night-curvature.md) adds an amount. The [new model](night-scale-plan.md) learns a fraction. For example, a 10% correction adds 0.05 to a cell starting at 0.5 and 0.20 to one starting at 2.0.

We divide each training error by the cell's two-reading average, using 0.1 as the smallest divisor. At prediction time we multiply the predicted fraction by the new cell's own average with the same floor, then add the result to the original average. The floor affected **0 of 112** eligible original tracks, **2 of 153** additional ablation tracks and **1 of 91** WKS220 tracks. All three affected tracks had outcomes.

## How accurate were the forecasts?

Lower mean absolute error is better. The unit is the movie's median brightness at hour 4. The two original comparisons weight movies equally. Holding out a date excludes every training movie from the test date. For transfer we trained on the three originals and weighted [filename groups](night-weighting.md) equally.

| Forecast | Hold out movie | Hold out date | Additional ablation | WKS220 |
| --- | ---: | ---: | ---: | ---: |
| Current reading | 0.19283 | 0.19283 | 0.19181 | 0.41621 |
| Average of two readings | 0.15292 | 0.15292 | 0.18186 | 0.42501 |
| Earlier additive correction | 0.14289 | 0.14404 | 0.21500 | 0.42489 |
| **Proportional correction** | **0.14608** | **0.14363** | **0.21504** | **0.41548** |
| Square root of the scale | 0.14399 | 0.14174 | 0.20855 | 0.41920 |
| Scale only during training | 0.14661 | 0.14719 | 0.22337 | 0.42274 |
| Scale only at prediction | 0.14333 | 0.14109 | 0.20552 | 0.41774 |
| Shuffle training fractions within each movie | 0.16212 | 0.16722 | 0.19726 | 0.41549 |

The proportional model needed at most 0.14148 by movie and 0.15135 by date. It cleared only the date limit. Scored outcomes were available for 56 original tracks, 126 additional ablation tracks and 76 WKS220 tracks.

## Why the WKS220 average needs care

Transfer required beating both simple forecasts in both groups. The proportional correction beat the two-reading average in just one of seven WKS220 movies. In that movie, `WKS220_xy11`, it reduced error from 2.07888 to 1.93848 over five scored tracks. That one gain outweighed six losses. All seven movies share one filename prefix.

Giving each scored WKS220 track equal weight reversed the comparison. The proportional model scored 0.28456, the two-reading average 0.28249 and the current reading 0.28305. On additional ablation movies the proportional model scored 0.21897 with equal movie weights, 0.21839 by recording date and 0.22506 by scored track. It lost to both simple forecasts under all three weightings. These familiar recordings can help compare models but cannot establish a biological or optical explanation.

## Reproduce

After the [original and additional movie setup](night-reliability.md#reproduce), run from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m space_temp.night_scale --training data/tracks --data data/perturbations
diff -r results/night/scale runs/night/scale
python -m unittest discover -s tests -p test_night_scale.py
```

[Code](../src/space_temp/night_scale.py) · [Tests](../tests/test_night_scale.py) · [Decision](../results/night/scale/decision.csv) · [Errors](../results/night/scale/summary.csv) · [By movie](../results/night/scale/folds.csv) · [Floor counts](../results/night/scale/floors.csv)
