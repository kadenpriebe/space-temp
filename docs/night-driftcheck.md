# A brightening correction hurt on the next recording session

**The correction failed.** We tested the [earlier observation](night-return.md) that a shift learned in the same movie might improve the latest reading. In WKS220, mean absolute error rose from **0.168 to 0.224**, about 33% worse. We could check 89 of 104 [forecasts locked before scoring](https://github.com/kadenpriebe/space-temp/commit/b4f9c509ac7c68d94cc31b832f503739239107be).

| Condition | Scored fields | Tracks | Latest reading | Correct in this field | Correct from other fields |
| --- | ---: | ---: | ---: | ---: | ---: |
| IWP2 | 1 | 30 | 0.20605 | 0.20364 | 0.20605 |
| CHIR | 3 | 24 | 0.14181 | 0.30666 | 0.21303 |
| WntCond | 3 | 35 | 0.15654 | 0.16060 | 0.15752 |
| **Conditions weighted equally** | **7** | **89** | **0.16814** | **0.22363** | **0.19220** |

All forecasts use data through frame 59 to predict frame 79, about four hours ahead. Error is in units of the median brightness at frame 59. We averaged tracks within each field and fields within each condition. Lower is better.

The [test](night-driftcheck-plan.md) required at least two usable fields per condition. Only one IWP2 field qualified. Other fields in that condition had no usable practice estimate either, so that comparison falls back to the latest reading. Giving each tracked cell equal weight still raised error from 0.166 to 0.194. Excluding practice errors that shared the current measurement raised the equal-condition error to 0.252.

**One field explains most of the loss.** Earlier errors in CHIR field 11 suggested adding 0.514 to every forecast. Dropping that field nearly erased the difference, with 0.17693 for corrected versus 0.17640 for current. No single-field omission with all conditions still represented made the correction beat the latest reading. We kept every field in the main comparison.

All nine fields share a recording code. Different conditions, measurement properties or tracking losses could account for the difference from other recordings. These comparisons measure how well a movie's average shift persists. They cannot show that individual cells have become more predictable.

## Reproduce

Start with the [frozen forecasts](night-driftcheck-fit.md). The scorer checks both tables before resolving any late outcomes.

```sh
python -m space_temp.night_driftcheck --data data/perturbations --score
diff -r results/night/driftcheck-score runs/night/driftcheck-score
```

[Decision](../results/night/driftcheck-score/decision.csv) · [All models](../results/night/driftcheck-score/summary.csv) · [Fields](../results/night/driftcheck-score/movies.csv) · [Omissions](../results/night/driftcheck-score/leaveout.csv)
