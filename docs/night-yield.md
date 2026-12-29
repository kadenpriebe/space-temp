# Did training for the decision improve it?

**No consistent gain.** We taught the model to predict whether spending a slot on a family would yield a high ISL1 measurement. On one test date this found six families, two more than either short-history control. In the opposite direction it found just one. Training on all families, including those lost to follow-up, did not fix the [gap between ranking and choosing](night-reverse.md).

## Follow three families per field

At hour 24, a family uses one slot. A useful result requires a linked final stain with a family average at least 0.75 on the relative ISL1 scale. Unobservable outcomes count against the budget. Current uses tracking and the latest reporter image. Burst includes four more images over the last 40 minutes. The new model selected earlier times using only the [training date](night-yield-fit.md). We [locked the lists](https://github.com/kadenpriebe/space-temp/commit/b5837f402d82e97cb8ddd4be60676c9df149bac5) before scoring these comparisons.

| Test date | Slots | Current | Burst | Every six hours | Selected on training date | Earlier cell model at same selected times |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021 | 12 | 0 | 1 | 1 | **1** | 0 |
| 2022 | 18 | 4 | 4 | 3 | **6** | 7 |

When training on 2021, the model chose hours 4, 6, 16, 20 and 24. Its six hits in 2022 came with at least one field losing a hit against each control. Training on 2022 chose hours 4, 14, 16, 22 and 24. Eight of those 12 selections in 2021 had no usable outcomes. The training winner's [nine hits in 18 validation slots](night-yield-fit.md) gave little assurance about these different conditions.

Predicting only the availability of any outcome at the selected times reduced lost slots from eight to three in 2021 and from two to zero in 2022. It found three hits on each date. Optimizing for observable families can change which biology gets measured.

## What if we changed the times?

The [plan](night-yield-plan.md) required two additional hits and no loss in any field. Timing compares the new model against its own Current and Burst controls. Learning compares it against the earlier cell model with the same five images. The following counts use **all 495 schedules**, including the fixed six-hour interval. Each count requires the very same schedule to pass on both test dates.

| Follow-up | Timing passed | Learning passed | Both passed |
| --- | ---: | ---: | ---: |
| Registered descendants | 3 | 1 | 0 |
| Uninterrupted | 0 | 0 | 0 |
| Every eligible family member has a result | 34 | 0 | 0 |

Under the all-member rule, both 2021 short-history controls yielded zero hits. This made the timing comparison easier to pass. The selection bar is demanding at these small budgets. The family model fits squared error for each binary outcome. The three-slot budget enters when selecting times and evaluating choices. The model also changes aggregation and adds family size, so a difference cannot be attributed solely to the label. Both dates and all endpoints are familiar. These are comparisons within one study, with correlated schedules and a hypothetical capacity limit.

## Reproduce

After the [training step](night-yield-fit.md) and [earlier cell forecasts](night-reverse-fit.md), run

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m space_temp.night_yield_score --data data/teague
diff -r results/night/yield-score runs/night/yield-score
```

The scorer checks both sets of forecasts and all 9,940 earlier field-level decisions under the original and uninterrupted follow-up rules. Two input copies gave identical results.

[Code](../src/space_temp/night_yield_score.py) · [Tests](../tests/test_night_yield_score.py) · [Selected comparisons](../results/night/yield-score/decision.csv) · [Counts](../results/night/yield-score/counts.csv) · [Full grid](../results/night/yield-score/grid.csv) · [2021 fields](../results/night/yield-score/fields_210827.csv) · [2022 fields](../results/night/yield-score/fields_220928.csv)
