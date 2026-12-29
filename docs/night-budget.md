# When do 15 well-placed readings beat 30 spread across a tissue?

**When we knew the region of interest, 15 targeted protein readings beat 30 general readings on the original tonsil maps. That advantage disappeared on a different assay.** Better placement still helped on the other lab's tonsil and lymph node sections when both strategies got 15 readings.

## What a reading buys

We started with a full RNA map of each tissue section and a model trained on other tissue. We hid the protein measurements inside a region covering a quarter of the section. Both strategies could buy measurements at the same 320 candidate sites **outside** it. Each site gave all the protein values in that panel.

1. Take the same five initial sites in both plans.
2. Plan the rest in advance. **General** tries to reduce uncertainty in the candidate pool. **Targeted** tries to reduce uncertainty in the hidden region.
3. Predict the rank of each spot in the hidden region for each protein. Use the same model and correction for both plans within an assay. Score the hidden proteins only after the predictions are complete.

The [plan](night-budget-plan.md) set a separate decision for each study. Our primary comparison uses 128 new choices of the hidden region on every section. These are repeated tests of familiar tissue, so 128 comparisons do not mean 128 samples.

## How much did targeting help?

Higher mean rank correlation is better. Each comparison averages markers and masks, then sections within donor for the original assay, then the two donors or two external sections equally.

| Study | No new readings | General 15 | Targeted 15 | General 30 | Targeted 15 wins over general 30 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sprox-seq tonsil, 8 protein estimates | 0.71083 | 0.71685 | **0.72646** | 0.72192 | 107 / 128 |
| External tonsil, 7 markers | 0.40523 | 0.45267 | 0.46157 | **0.47179** | 39 / 128 |
| External lymph node, 7 markers | 0.22107 | 0.21987 | 0.22579 | **0.23180** | 47 / 128 |

The difference comes down to how much is gained by buying 15 more general readings. In the original assay, improved placement gained 0.00961 while the extra readings gained 0.00507. In external tonsil, placement gained 0.00890 while the extra readings gained 0.01913. In lymph node the corresponding gains were 0.00592 and 0.01193.

| Planned check for regions | Required | Original tonsil | External tonsil | Lymph node |
| --- | ---: | ---: | ---: | ---: |
| Targeted 15 minus general 30 | ≥ −0.002 | +0.00454 | −0.01023 | −0.00601 |
| Same difference in the worse donor or section | ≥ −0.005 | +0.00449 | −0.01088 | −0.00756 |
| Targeted 15 minus general 15 | ≥ 0.002 | +0.00961 | +0.00890 | +0.00592 |
| General 30 minus no readings | ≥ 0.010 | +0.01109 | +0.06656 | +0.01073 |
| **All four conditions** | | **Pass** | **Miss** | **Miss** |

**Scattered sites were different.** For scattered targets, using only 15 targeted sites lost 0.01301, 0.02237 and 0.02062 respectively against 30 general sites. In the original assay, the smaller plan lost all 128 scattered comparisons. The [full curves](../results/night/budget/summary.csv) include seven budgets for both tasks and the original and fresh masks.

## Why the difference matters

Targeting moved readings closer to the region. In the original study the average distance to the nearest hidden spot fell from 15.61 to 6.97 typical spot spacings. In external tonsil it fell from 20.54 to 17.54. In lymph node it fell from 18.73 to 16.95. The original plan combines location and RNA similarity. The other assay uses RNA similarity for choosing sites. Panels, reference models and the accuracy of the starting map differ too.

The original assay uses [relative protein estimates from paired probes](night-margins.md) and the [same correction as the feedback experiment](night-boundary.md). The other assay uses [processed protein measurements](night-paired.md) and an [equal blend of local and reference predictions](night-blend.md). We cannot attribute the difference to the assay alone. A site count in a replay does not establish how much time, money or tissue a physical system would save. Neither strategy needed feedback.

## Reproduce

Follow the [source setup](../README.md#run-the-experiments) and [external data setup](night-paired.md#reproduce). The code checks 16 archived comparisons, including the exact arithmetic of the earlier blend. Reordering floating-point operations changed ties in predicted ranks in an initial implementation. We restored the archived interpolation and retained its original verification tolerance.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m space_temp.night_budget --data data --out runs/night/budget
diff -r results/night/budget runs/night/budget
```

[Code](../src/space_temp/night_budget.py) · [Tests](../tests/test_night_budget.py) · [All comparisons](../results/night/budget/comparisons.csv) · [Donors and sections](../results/night/budget/donors.csv)
