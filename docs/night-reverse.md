# Better rankings often failed to buy better choices

**296 out of 495 schedules cleared the ranking rule on both recording dates. Only 12 cleared the selection rule on both.** Eleven cleared both rules. Requiring uninterrupted follow-up reduced that last count to zero.

We trained on one [human stem-cell recording](night-teague.md), predicted the other, then reversed the dates and retrained. In both cases we used tracking and the current reporter image at hour 24. Current stopped there. Burst added the previous four ten-minute frames. The other schedules used four earlier reporter images on a two-hour grid from hour 0 to hour 22. We [locked all forecasts and family rankings](https://github.com/kadenpriebe/space-temp/commit/d2a6d9d2f12a00a9943899e697c79b5401489db0) before these comparisons.

## Start with a simple six-hour interval

The [primary schedule](night-reverse-plan.md) uses hours 0, 6, 12, 18 and 24. A hit means one selected family reached the 0.75 threshold for its average relative ISL1 stain. We allocated three slots per field and counted missing outcomes as misses. Ranking uses all three stains on cells with registered descendants.

| Date predicted | Readings | Mean rank correlation | Hits | Slots with no outcome |
| --- | --- | ---: | ---: | ---: |
| 2021 | Current | 0.198 | 1 / 12 | 6 |
| 2021 | Burst | 0.189 | 3 / 12 | 4 |
| 2021 | Every six hours | **0.235** | **3 / 12** | 6 |
| 2022 | Current | 0.290 | 4 / 18 | 3 |
| 2022 | Burst | 0.240 | 4 / 18 | 4 |
| 2022 | Every six hours | **0.327** | **4 / 18** | 0 |

The average rank gain exceeded 0.030 against both controls on both dates. In 2022 it beat the harder field comparison in just three of six fields, one short of a majority. It tied Burst for hits on both dates. The [eight-hit result](night-burst.md) used times selected on 2021. We cannot treat that choice as fixed independently of the 2021 outcomes.

## How often did spacing work?

Each number counts schedules out of 495. Ranking requires a gain of 0.030 and improvement in a strict majority of fields against **each** control. Selection requires at least two additional hits and no field with fewer hits against **each** control. Both dates means the same schedule passed in each direction.

| Follow-up | Date predicted | Ranking | Selection | Both rules |
| --- | --- | ---: | ---: | ---: |
| Registered descendants | 2021 | 459 | 16 | 16 |
| Registered descendants | 2022 | 302 | 140 | 118 |
| Registered descendants | Both dates | **296** | **12** | **11** |
| Uninterrupted | 2021 | 44 | 2 | 0 |
| Uninterrupted | 2022 | 396 | 94 | 81 |
| Uninterrupted | Both dates | 41 | 1 | 0 |

The schedules use overlapping images of the same cells. Their counts describe sensitivity to timing. They cannot predict a replication probability. The four 2021 fields span several conditions, while the six 2022 fields cover only one. Both dates were studied previously. The tasks differ too. A rank correlation can improve because of SOX2 or NANOG while the selected families depend only on ISL1. The next test needs a genuine decision, tracked losses and new dates.

## Reproduce

After the [forecast step](night-reverse-fit.md), run the following. Two separate runs matched all published bytes.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m space_temp.night_reverse_score --data data/teague
diff -r results/night/reverse-score runs/night/reverse-score
```

[Code](../src/space_temp/night_reverse_score.py) · [Tests](../tests/test_night_reverse_score.py) · [Primary](../results/night/reverse-score/decision.csv) · [Counts](../results/night/reverse-score/counts.csv) · [Every schedule](../results/night/reverse-score/grid.csv) · [2021 fields](../results/night/reverse-score/fields_210827.csv) · [2022 fields](../results/night/reverse-score/fields_220928.csv)
