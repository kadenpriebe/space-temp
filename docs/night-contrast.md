# Geometry helped tell cells apart in the first three movies only

We subtracted each movie's average error before fitting the geometry model. This lets different movies have different overall changes in brightness. In the three original organoid recordings, the model improved the prediction of **differences between cells** by about 6.2% relative to the two-reading average. The [previous geometry model](night-curvature.md) already had nearly the same advantage. In ten additional movies the new correction made the differences harder to predict.

## Absolute error in hour 8 brightness

| Method | Original by movie | Original by date | Additional ablation | WKS220 |
| --- | ---: | ---: | ---: | ---: |
| Two readings | 0.15292 | 0.15292 | 0.18186 | 0.42501 |
| Original nonlinear correction | 0.14289 | 0.14404 | 0.21500 | 0.42489 |
| Remove mean correction at test time only | 0.14487 | 0.14977 | 0.19423 | 0.43389 |
| Keep mean correction only | 0.15436 | 0.15967 | 0.20425 | 0.41555 |
| **Remove means when fitting and testing** | **0.14485** | **0.14984** | **0.19459** | **0.43423** |
| Shuffle errors within each training movie | 0.16301 | 0.17265 | 0.18596 | 0.42441 |

The new fit missed the [movie goal](night-plan.md) of 0.14148 and passed the 0.15135 date check. On additional movies it did better than the original nonlinear correction, but subtracting the mean prediction at test time alone did just as well. The average corrections use the entire eligible test roster at hour 4 before any tracks are lost.

## Absolute error in the difference between two cells

For cells A and B, compare the predicted gap in brightness with the measured gap. A shared shift cancels, even if it is very large. The units are still fractions of the movie's median brightness at hour 4. Lower is better.

| Method | Original by movie | Original by date | Additional ablation | WKS220 |
| --- | ---: | ---: | ---: | ---: |
| Two readings | 0.23173 | 0.23173 | 0.22278 | 0.38859 |
| Original nonlinear correction | 0.21735 | 0.21691 | 0.23424 | 0.39463 |
| **Remove means when fitting and testing** | **0.21731** | **0.21708** | **0.23487** | **0.39524** |
| Shuffle training errors | 0.25002 | 0.26795 | 0.22331 | 0.38680 |

We [required a 5% gain](night-contrast-plan.md) over both unadjusted and nonlinear forecasts and a gain over shuffled training errors in each of the first and third columns. Neither test passed. The shuffling check even beat the new fit in the extra recordings.

Scores average over tracks or pairs in a movie first. The original analysis weights the three movies equally, the extra recordings weight filename groups equally and the WKS220 recordings share one group. The same 56, 126 and 76 measured outcomes enter both tables. Pairs share cells and recordings.

## Reproduce

Use the [organoid data setup](night-reliability.md#reproduce). Before scoring differences the program checks the sizes and baseline errors against previous runs.

```sh
python -m space_temp.night_contrast --training data/tracks --data data/perturbations
diff -r results/night/contrast runs/night/contrast
```

[Code](../src/space_temp/night_contrast.py) · [Tests](../tests/test_night_contrast.py) · [Decisions](../results/night/contrast/decision.csv) · [Brightness](../results/night/contrast/summary.csv) · [Differences](../results/night/contrast/pairs.csv) · [Per movie](../results/night/contrast/folds.csv)
