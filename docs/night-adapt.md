# Can a movie teach us how to forecast itself?

**The forecast improved on additional movies relative to a model trained elsewhere. Much of that improvement survived shuffling the practice answers.** We found no clear evidence that the model learned a useful local correction from the early frames.

## How it worked

We used the first four hours of each movie to practice predicting the same reporter over shorter intervals. For example, use hours 0 and 2 to predict hour 4. Compare the prediction with what happened. Use those mistakes to adjust the hour 8 forecast. The [plan](night-adapt-plan.md) fixes the windows, model and comparisons. Every practice answer is available at forecast time.

We used 21 overlapping practice windows per eligible track with three different forecast lengths. A second model trained on other movies made the [external forecast](night-curvature.md). We gave local practice 25% weight, increasing it when depth or changes in neighbor distance fell outside the external training range. Only 9 of 153 eligible tracks in the ten additional movies were outside that range. This adjustment rarely affected them.

## What happened?

The target is reporter brightness at hour 8 divided by the movie median at hour 4. Lower mean absolute error is better. The first two columns score the same three movies, excluding training data first by movie and then by date. The next three columns differ only in [how the same ten recordings are weighted](night-weighting.md).

| Rule | Original movie | Original date | Extra by prefix | Extra by date | Extra by track | WKS220 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current reading | 0.19283 | 0.19283 | 0.19181 | 0.19032 | **0.17286** | **0.41621** |
| Two-reading average | 0.15292 | 0.15292 | **0.18186** | **0.18121** | 0.18677 | 0.42501 |
| External only | **0.14289** | 0.14404 | 0.21500 | 0.21628 | 0.22528 | 0.42489 |
| Local only | 0.15648 | 0.15648 | 0.18307 | 0.18433 | 0.17860 | 0.47726 |
| Fixed 25% local | 0.14506 | **0.14168** | 0.19968 | 0.20038 | 0.20706 | 0.41701 |
| **Primary, vary local weight** | 0.14574 | 0.14513 | 0.19763 | 0.19880 | 0.20539 | 0.42813 |
| Exclude the query track from practice fits | 0.14586 | 0.14529 | 0.20235 | 0.20181 | 0.20778 | 0.44491 |
| Shuffle practice errors | 0.14531 | 0.14472 | 0.19651 | 0.19797 | 0.20522 | 0.42061 |
| Replace practice with two-reading average | 0.14594 | 0.14545 | 0.20017 | 0.20226 | 0.21067 | 0.42027 |

The primary rule missed the original movie threshold of 0.14148, passed the date check of 0.15135 and missed the transfer requirement. A single fixed shuffle did slightly better in both original splits and under all three extra weightings. Removing a track from its own practice fits still uses the observed positions and frame medians of all eligible measurements. The [full table](../results/night/adapt/summary.csv) also shows each short interval separately.

The three cohorts contributed 56 of 112, 126 of 153 and 76 of 91 eligible tracks with an observable endpoint. Short windows share cells, frames and tracking decisions. These previously studied movies cannot supply independent validation.

## Reproduce

Use the [data setup](night-reliability.md#reproduce), then run

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_adapt --training data/tracks --data data/perturbations
```

[Code](../src/space_temp/night_adapt.py) · [Tests](../tests/test_night_adapt.py) · [Mixture weights](../results/night/adapt/mixtures.csv) · [Movie scores](../results/night/adapt/folds.csv) · [Decision](../results/night/adapt/decision.csv)
