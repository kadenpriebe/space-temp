# Four earlier images or one more family?

**One extra family per field nearly closed the gap.** In the 2022 recording, the model using only the current reporter image found four hits with three slots per field, seven with four slots and eight with five. The model with spaced images found eight with three slots. The extra images saved follow-up work in this replay. We do not know which option would cost less.

This is a post hoc question about [the same human stem cells](night-burst.md). Suppose the time saved by skipping four earlier reporter images could be spent following additional families. Both options still need ordinary tracking. We know neither the conversion rate nor whether those resources can be exchanged. An image covers an entire field, while one family can have several branches.

## Hold the model fixed, expand the list

We used the [locked family rankings](night-reverse-fit.md). We kept three choices per field for every five-image method. For Current, we added the fourth, fifth and sixth families in their original order. Each family with no linked outcome used up a slot. A hit again required a mean relative ISL1 stain of at least 0.75. The first two columns count hits out of all slots. The last two also require [an outcome for every eligible family member](night-members.md).

| Reporter images and follow-up per field | 2021 | 2022 | 2021 complete | 2022 complete |
| --- | ---: | ---: | ---: | ---: |
| Spaced at hours 2, 14, 16, 20, 24 with 3 slots | 2 / 12 | **8 / 18** | 2 | 4 |
| Every six hours with 3 slots | 3 / 12 | 4 / 18 | 3 | 2 |
| Late burst with 3 slots | 3 / 12 | 4 / 18 | 3 | 3 |
| Current with 3 slots | 1 / 12 | 4 / 18 | 1 | 3 |
| Current with 4 slots | 2 / 16 | **7 / 24** | 2 | 4 |
| Current with 5 slots | 2 / 20 | **8 / 30** | 2 | 5 |
| Current with 6 slots | 3 / 24 | 8 / 36 | 3 | 5 |

Current with five slots matched the spaced example's hit count in every field on both dates. In 2022 it shared seven of the eight successful families and used twelve more slots. With four slots it matched the spaced total on both dates under each of the three stricter follow-up rules, though individual fields could differ. The 2021 recording helped select the example's times. Neither direction provides an independent confirmation.

## What if we changed the schedule?

We kept all [495 schedules](night-reverse.md) and a fixed three-slot late burst. Each count below requires the same schedule to beat both Burst and Current on both dates. The strict rule requires at least two additional hits per date and no loss in any field. The simpler rule requires only a higher total on each date. Both use the original definition of a hit.

| Slots per field for Current | Strict rule | Higher totals |
| ---: | ---: | ---: |
| 3 | 12 | 48 |
| 4 | **0** | **6** |
| 5 | 0 | 2 |
| 6 | 0 | 2 |

With four slots for Current, 16 schedules passed the strict rule on 2021 and one passed on 2022. None passed on both. This is a demanding comparison. Six schedules still earned more hits on each date. They reuse the same recordings, so choosing one after inspecting these results would require a new test.

**What to measure next.** For each field, log the extra imaging time and the time to follow one more family. If three follow-ups are a hard limit, use equal slots. If imaging and follow-up share a time budget, compare the alternatives that actually fit in that budget. Record lost slots and imaging damage. A better hit rate and a greater number of hits answer different questions.

## Reproduce

After the [input setup](night-replay.md), use the two public recordings from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m space_temp.night_capacity --data data/teague
diff -r results/night/capacity runs/night/capacity
python -m unittest discover -s tests -p test_night_capacity.py
```

The program checks the forecasts and complete rankings against the earlier fingerprints, then verifies every original three-slot field count and both dates' grid totals. A separate calculation reproduced the named comparisons and both columns of the schedule table.

[Code](../src/space_temp/night_capacity.py) · [Tests](../tests/test_night_capacity.py) · [Totals and overlap](../results/night/capacity/summary.csv) · [Fields](../results/night/capacity/fields.csv) · [Schedule checks](../results/night/capacity/grid.csv)
