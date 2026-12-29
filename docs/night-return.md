# Does a tissue's own forecast history help on a return visit?

**Yes for correcting a two-reading average. The simpler strategy of keeping the latest reading still beat that corrected average.** We used the first 11.8 hours of each movie to predict reporter brightness four hours later. We could check 209 of the 283 predictions, spanning all 13 organoid movies and nine recording dates.

Within each movie we had three earlier chances to practice. At each practice cutoff, predict brightness four hours ahead by averaging the current reading with the one four hours earlier. Compare the forecast with what happened. Add half the average of those median signed errors to the next forecast.

| Forecast | By movie | By date | By track |
| --- | ---: | ---: | ---: |
| Two readings | 0.21194 | 0.20990 | 0.22010 |
| Two readings, correct using other dates | 0.21129 | 0.21135 | 0.21539 |
| **Two readings, correct using this movie** | **0.18482** | **0.18130** | **0.19706** |
| Current | 0.18065 | 0.17500 | 0.18745 |
| Current, correct using this movie | 0.16976 | 0.16339 | 0.17954 |

Lower mean absolute error is better. The unit is the movie's median brightness at frame 59. We [locked every prediction](https://github.com/kadenpriebe/space-temp/commit/3dccd6cf84766db6cdf7ac437867d7aa5232709a) before looking up the answers at frame 79. The [plan](night-return-plan.md) required 5% lower error than each of the two-reading average, the cross-date correction and the current reading. We got 12.8% lower, 12.5% lower and **2.3% higher**, respectively. The test missed.

## What carried over?

The earlier error and the later error for the two-reading average pointed in the same direction in 10 of 13 movies. Their Spearman correlation across movies was 0.863. A common adjustment can compensate for a sample getting dimmer or brighter together. It cannot change which cell ranks highest.

| Condition | Scored / eligible | Two readings | Corrected two | Current | Corrected current |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 65 / 114 | 0.22348 | 0.22299 | 0.18817 | 0.19025 |
| Ablation | 88 / 93 | 0.25520 | 0.21328 | 0.22650 | 0.21035 |
| Ablation with palbociclib | 56 / 76 | 0.13839 | 0.11349 | 0.10623 | 0.09349 |

The last column is a planned control. It corrects the latest reading with past mistakes of that same rule. It reduced error by 6.0% overall by movie but did worse in the three original movies. It is a lead for a separate experiment. One movie had just one of 15 targets still measurable. Grouping by track reduces the influence of that movie and gives more influence to long surviving trajectories.

The three practice intervals overlap. Their latest answer shares a measurement with the start of the forecast. Tracking and changes in imaging conditions could explain these differences. We have no independent measurement of the same molecules to distinguish optical effects from biological changes.

## Reproduce

Use the [forecast setup](night-return-fit.md). The scorer regenerates the practice values and fingerprints and verifies both files before resolving any future labels.

```sh
python -m space_temp.night_return_score --training data/tracks --data data/perturbations
diff -r results/night/return-score runs/night/return-score
```

[Code](../src/space_temp/night_return_score.py) · [Tests](../tests/test_night_return_score.py) · [Decision](../results/night/return-score/decision.csv) · [Scores](../results/night/return-score/summary.csv) · [Outcomes by movie](../results/night/return-score/movies.csv)
