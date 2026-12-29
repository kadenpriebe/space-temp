# Does a five-image burst give the same answer?

**Here the timing mattered.** In six microscope fields, the model given five readings across the day selected eight high-ISL1 families out of 18 slots. A model given the last five images selected four. That advantage fell to one extra hit if we required uninterrupted tracking through the final stain.

We used the same 288 eligible cells in 146 families, the same three slots per field and the same tracking data throughout. Both models had the current SMAD4 image, at hour 24. The [plan](night-burst-plan.md) changed only the time of the other four reporter images. We [froze the model outputs and choices](https://github.com/kadenpriebe/space-temp/commit/e9aa9de65240a98f4a022fadb9575121e8f1e155) before this comparison. Both wells and the results from [related forecasts](night-visit.md) were already familiar.

## What did the extra readings buy?

| Earlier readings | Mean rank correlation | Hits in well 1 | Hits in well 2 | Hits / 18 | No outcome | Stricter hits / 18 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| None | 0.290 | 1 | 3 | 4 | 3 | 1 |
| Last 40 minutes | 0.240 | 1 | 3 | 4 | 4 | 1 |
| Hours 2, 14, 16, 20 | **0.402** | **2** | **6** | **8** | **1** | **4** |

- **Ranking.** We scored 193 cells with linked outcomes. We averaged within-field Spearman correlations for ISL1, SOX2 and NANOG with equal weights for wells and stains. Spaced readings improved the ranking relative to both alternatives in both wells.
- **Selection.** At hour 24, each rule chose three families per field based on mean predicted ISL1. We counted a hit for a family averaging at least 0.75 in the [final relative stain](night-slots.md), or 0.85 in the stricter column. A family with no result used up a slot. Spaced readings added one hit in each of four fields and tied in two. Both planned checks passed under the original follow-up rule.
- **Tracking losses.** Requiring uninterrupted links left just 108 scorable cells. Spaced readings still ranked the stains better, 0.279 versus 0.130 for Burst and 0.156 for Current. But 9 of its 18 slots lost every outcome. Only **two** hit, versus **one** each for Burst and Current. All remaining hits came from the same field. This misses the required two extra hits.

## Why did the earlier analysis find six?

The [earlier selection](night-slots.md) first interpolated the readings and summarized four time intervals and a mean. The primary test here used the four earlier values directly, ranked within each field. In the interpolated comparison, spaced readings found six hits versus four for Burst. Of 32 random schedules with the interpolated summaries, 11 found at least six hits and three found eight. The choice of model matters. We have no basis to call these four times uniquely useful.

Uniformly drawing three families per field gives a [2.86% chance of at least eight hits](../results/night/slot-random/distribution.csv) on these fields. That is a comparison to random selection, **not a significance test** against either model. Many forecasts share these outcomes. Earlier images could help through better tracking or less correlated noise. No imaging costs, damage or real allocation decisions were measured.

## Reproduce

Follow the [input and prediction steps](night-burst-fit.md). The scorer checks the earlier fingerprints before reading the test outcomes. Two runs from separate input folders produced byte-identical tables.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m space_temp.night_burst_score --data data/teague
diff -r results/night/burst-score runs/night/burst-score
```

[Code](../src/space_temp/night_burst_score.py) · [Tests](../tests/test_night_burst_score.py) · [Decision](../results/night/burst-score/decision.csv) · [Totals](../results/night/burst-score/summary.csv) · [Fields](../results/night/burst-score/fields.csv) · [Rank correlations](../results/night/burst-score/correlations.csv)
