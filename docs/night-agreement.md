# Does a better ranking help choose three families?

**Even when we ranked families against the exact definition of a hit, 110 schedules improved the ranking on both dates. Only 11 of those also improved the three choices enough to pass the selection rule.** In 47 cases, at least one control actually found more hits on one of the dates.

This is a **post hoc** check of the [two-way timing experiment](night-reverse.md) in human stem cells. At hour 24 the hypothetical microscope can follow three families per field. We want families whose descendants later rank high for the protein ISL1. The original comparison ranked individual cells across three proteins but selected families for ISL1 alone. We changed what we scored and kept every forecast and choice fixed.

## How much did the target matter?

We evaluated all 495 combinations of four earlier SMAD4 images on a two-hour grid plus the current image. Current uses the current image only. Burst uses the last five images. Every model receives ordinary tracking. One direction trains on 2021 and predicts 2022. The reverse direction trains on 2022 and predicts 2021.

Each number counts schedules. Both dates means the **same schedule** passes in each direction. The last column counts schedules that also pass the original selection test on both dates.

| What we asked the model to rank | 2021 | 2022 | Both dates | Also passed selection |
| --- | ---: | ---: | ---: | ---: |
| Cells, average across three stains | 459 | 302 | 296 | 11 |
| Same cells, ISL1 only | 369 | 356 | 294 | 12 |
| Families with a measured ISL1 outcome | 298 | 304 | 210 | 7 |
| All families, missing outcomes given zero | 214 | 142 | 93 | 0 |
| All families, hit or miss | 113 | 377 | 110 | 11 |

**Changing proteins barely changed the total but changed which schedules passed.** Across both dates, 231 schedules passed both cell rankings. Scoring ISL1 alone removed 65 and added 63. Moving from ISL1 in cells to measured families removed 114 and added 30. These comparisons overlap, so the rows cannot be subtracted to assign a cause to each missed choice.

For each family, average the predicted ISL1 scores of **all** eligible cells at hour 24. Compare this with the measured average across cells with registered descendants. Giving a missing family zero is a sensitivity check on the value of follow-up. Missing families have unknown stain levels. The last row replaces the stain level with a one for a family reaching 0.75 in mean relative ISL1 and zero for every other family, including losses.

## What happened to those 110 schedules?

We kept the [original decision rules](night-reverse-plan.md). For ranking, Spearman correlation must improve by at least 0.030 on average and increase in a strict majority of fields against each control. For selection, count hits among the same three reserved slots per field. Require two extra hits on each date against each control, with no field losing hits.

| Smallest gain in total hits across the two dates and two controls | Schedules |
| --- | ---: |
| Fewer hits than a control | 47 |
| Tie at worst | 29 |
| One extra hit at worst | 22 |
| At least two extra hits, but a field lost hits | 1 |
| At least two extra hits and no field lost hits | **11** |

Overall, 12 schedules passed the selection rule on both dates. One of those missed the hit ranking rule. Improving the order of families far below third place can raise correlation without changing any selection. The two rules also have different thresholds. Their disagreement cannot tell us the effect of capacity alone.

## What about the fixed six-hour schedule?

These are the smaller of the two correlation gains over Current and Burst. The last column compares the actual hit counts.

| Test date | Three stains | Cell ISL1 | Measured family ISL1 | Hit or miss | Hits, spaced / Burst / Current |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2021 | +0.037 | +0.019 | −0.012 | −0.002 | 3 / 3 / 1 |
| 2022 | +0.036 | +0.029 | −0.002 | +0.016 | 4 / 4 / 4 |

The average gain for three stains cleared 0.030 on each date. The ISL1 gains fell short, and the schedule tied Burst for slots yielding a hit on both dates.

## How much can we conclude?

Requiring uninterrupted tracking left 20 schedules that passed the hit ranking on both dates. One passed selection, and none passed both. A field in 2022 had only four measured families, below the minimum of five. We marked the measured-family ranking inconclusive there and across both dates. The hit comparison still uses every eligible family.

These schedules reuse images, outcomes and two familiar recording dates. Their counts describe sensitivity to the question we ask. To evaluate a new microscope, decide first which samples will receive scarce follow-up and what makes a slot useful, then test that decision on new recordings.

## Reproduce

Follow the [forecast setup](night-reverse-fit.md). The program checks the old fingerprints and reproduces the published field results, schedule scores and decisions. It preserves exact ties in family averages by using fractions derived from the half-integer stain ranks. A numerical check counting field wins only above 10⁻¹² changes uninterrupted 2022 three-stain ranking passes from 396 to 395 and joint passes from 81 to 80. All two-date totals are unchanged.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m space_temp.night_agreement --data data/teague
diff -r results/night/agreement runs/night/agreement
python -m unittest discover -s tests -p "test_night_agreement.py"
```

[Code](../src/space_temp/night_agreement.py) · [Tests](../tests/test_night_agreement.py) · [Counts](../results/night/agreement/counts.csv) · [Overlaps](../results/night/agreement/overlap.csv) · [Fixed schedule and controls](../results/night/agreement/primary.csv) · [All schedules](../results/night/agreement/grid.csv) · [2021 fields](../results/night/agreement/fields_210827.csv) · [2022 fields](../results/night/agreement/fields_220928.csv) · [Coverage](../results/night/agreement/coverage.csv)
