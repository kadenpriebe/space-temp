# The history model transferred unevenly

**The [frozen test](night-pha4.md) missed its target.** On 11 EPIC dates, using each cell’s earlier readings reduced error by **9.74%** relative to carrying forward its last value. Once the snapshot could use cell identity, the improvement narrowed to **3.30%**. History beat all three controls together on 7 dates. We had asked for at least 5% against each control, 9 dates and an advantage in both reporter groups.

| What the model could see | Mean absolute error | History’s reduction in error |
| --- | ---: | ---: |
| Latest reading, carried forward | 0.57568 | 9.74% |
| Latest reading, rank and identity | 0.53735 | 3.30% |
| Latest reading, rank, identity and 3D context | 0.55741 | 6.78% |
| **Also the same cell’s earlier readings** | **0.51962** | |

The model was trained on nine JIM767 movies. All 2,208 EPIC forecasts were [locked on GitHub](https://github.com/kadenpriebe/space-temp/commit/5eadd09be849f99788845aaea4213f869384847e) before scoring. The code checks both the roster and all forecast hashes before opening later signals. Error is measured in units of the recording’s interquartile range at cutoff. We averaged equally across cells within a series, series within a date and then dates. Lower is better.

## Where did history help?

| Group | Dates | Scored / forecast | Identity | History | Improvement over identity | Joint wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Promoter fusions | 8 | 1,289 / 1,475 | 0.54945 | **0.52448** | 4.55% | 6/8 |
| Protein fusions | 3 | 629 / 733 | **0.50508** | 0.50666 | −0.31% | 1/3 |
| RW10062, a promoter subgroup | 4 | 649 / 742 | 0.68020 | **0.64829** | 4.69% | 4/4 |

Three protein-fusion dates give little precision. Reporter group, strain, imaging era and signal properties vary together. The table cannot assign a difference to any one factor.

- **Pairing mattered on average.** Swapping earlier readings between similarly bright cells in the same broad lineage raised error from 0.51962 to 0.53645. The matched history won on 9 of 11 dates. The model with explicit information about the order of the middle readings scored 0.52341, slightly worse than the model with order-independent middle summaries. Repeated readings may help reduce noise.
- **A simpler snapshot was competitive.** Learning a correction from current brightness and rank alone scored 0.53709. History improved on this by 3.25%. Spatial features alone added to current brightness gave 0.56360. These results provide little evidence that 3D context improves this task.
- **No single date explains the miss.** Omitting one date at a time left the gain over identity between 2.61% and 3.89%. Omitting March 7, 2007, flagged for its wide cutoff signal spread, left 2.61%. Omitting the paired series on May 8, 2008 left 3.32%.
- **Some cells disappeared from follow-up.** We observed 1,918 of 2,208 exact names continuously over the next four frames. All 290 losses were missing or interrupted identities. None had a continuous name with a nonfinite final signal. Divisions can end a track. For a hypothetical missing reading, the absolute error difference cannot exceed the distance between forecasts. Applying that bound to all missing cells gives a possible mean gain over identity from −0.00754 to +0.03841, in cutoff spread units. This interval describes hypothetical completion, without assigning a daughter’s signal to a parent. It is not a confidence interval.

**What Space-Temp can take from this test.** A model trained on one collection can use the history of a specific cell in a different collection. The extra value over a learned snapshot was small and varied across recordings. This single-reporter comparison cannot show that repeated multiomic measurements are necessary or that chronological dynamics explain the improvement.

## Reproduce

Run from the repository root with the project installed.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_pha4_score
diff -r results/night/pha4-score runs/night/pha4-score
```

[Decision](../results/night/pha4-score/decision.csv) · [Summary](../results/night/pha4-score/summary.csv) · [Dates](../results/night/pha4-score/dates.csv) · [Series](../results/night/pha4-score/movies.csv) · [Date omissions](../results/night/pha4-score/omissions.csv) · [Code](../src/space_temp/night_pha4_score.py) · [Tests](../tests/test_night_pha4_score.py)
