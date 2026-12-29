# How much does a day of signaling add to ordinary cell tracking?

**The day-average model missed its target.** Tracking cell appearance and movement alongside the latest SMAD4 image raised the mean rank correlation from 0.270 to 0.439. Giving the model the recent signaling history and a day’s worth of earlier lineage information yielded 0.427. The order of earlier readings helped in a separate comparison, but its advantage over ordinary tracking disappeared when we gave each founder family an equal vote.

This test used [Teague et al.’s paired human stem-cell recordings](night-teague.md). The [plan](https://github.com/kadenpriebe/space-temp/commit/def9a651261fbc0f355151d4fd9df7c1a4130cdd) preceded fitting. We trained on four fields from the first date and [locked the forecasts](https://github.com/kadenpriebe/space-temp/commit/b74f84bb6af832e67a0b1d5295486e7eea60b40a) for six fields from the second date before scoring. Each prediction ranks the cell’s later ISL1, SOX2 and NANOG protein measurements within its field. Higher Spearman correlation is better. The two test wells and three markers receive equal weight.

## What each model knew

A cell born during the movie inherits the observed signaling history of its parent. We allow that link in the older history and require the same cell throughout the most recent two hours. Predictions stop one hour before the last live image. The three proteins are measured after fixation.

| Forecast | Mean | Well 1 | Well 2 |
| --- | ---: | ---: | ---: |
| Snapshot, including SMAD4 and nearby cells | 0.270 | 0.295 | 0.245 |
| Tracked, adding appearance and motion over time | 0.439 | 0.468 | 0.410 |
| Recent, adding the latest two hours of SMAD4 | 0.420 | 0.435 | 0.406 |
| Recent plus the earlier mean back to 12 hours | 0.417 | 0.421 | 0.413 |
| Recent plus four older readings six hours apart | 0.439 | 0.476 | 0.402 |
| **Day, Recent plus the mean over the preceding 22 hours** | **0.427** | **0.473** | **0.381** |
| Day with another founder’s earlier mean | 0.308 | 0.389 | 0.227 |
| Day plus four earlier block means, sorted by size | 0.420 | 0.454 | 0.385 |
| Day plus those four means in chronological order | 0.451 | 0.515 | 0.387 |
| Day plus the earlier local mean among nearby cells | 0.441 | 0.486 | 0.396 |

Tracked includes branch timing, earlier cell density and counts of available readings. It sees only the current SMAD4 levels. The earlier coverage counts can carry information about missing measurements.

**The key comparison is with Tracked and Recent.** Day improved on Recent by 0.0069 but trailed Tracked by 0.0116. Relative to the better control for each marker, Day gained 0.0355 for ISL1 and lost 0.0301 for SOX2 and 0.0401 for NANOG. We required 0.030 overall against both controls and improvement in both wells and at least two markers. Day beat Tracked in only two of six fields.

## What the other comparisons showed

- **Pairing passed.** Reassigning earlier means between different founder families matched on current signal, recent mean and division count cost 0.119 in correlation. The model uses information specific to the supplied history. This substitution can disrupt other associations too, so it cannot establish a causal effect.
- **Chronology passed its separate target.** The ordered model exceeded Day by 0.0237 and Sorted by 0.0312. Its advantage over the stronger of the two was 0.0412 in well 1 and only 0.0022 in well 2. It exceeded Tracked by just 0.0121 overall and trailed it in well 2.
- **Dense sampling and spatial history missed.** The earlier mean based on all observed readings trailed the four-reading alternative by 0.0116. Both include the same recent two-hour series. The spatial model beat Day by 0.0137, short of 0.020.

## Related cells and missing data

Of 599 eligible training cells, 531 had usable fixed endpoints. All 359 eligible test cells received forecasts, including 327 with a recorded division in the preceding day. We scored 313 cells. Of the rest, 23 branched, 20 had interrupted paths and three lacked a unique registration. A total of 184 distinct cells one day earlier led to the scored cells, with 148 distinct earliest observed founders.

| Scoring population | Units | Tracked | Day | Ordered |
| --- | ---: | ---: | ---: | ---: |
| All eligible registered cells | 313 | 0.439 | 0.427 | 0.451 |
| Only the study’s stored histories | 243 | 0.413 | 0.429 | 0.455 |
| Mean cell ranks within each founder family | 148 | 0.534 | 0.477 | 0.492 |
| One cell selected per founder before follow-up | 138 | 0.471 | 0.422 | 0.445 |

The starting roster had 163 founder families. We chose the lowest eligible cutoff ID per family before checking registration and retained 138 of those representatives. Changing the evaluation unit changes the task. Compare models within a row. The results are sensitive to which cells count and how much weight related cells receive.

**Implication for Space-Temp.** Ordinary tracking is a strong control. A useful next test would compare a few well-timed signaling readings with dense tracking across additional independent wells. These two wells on a single held-out date cannot establish an optimal cadence or generalization to organoids.

## Reproduce

The [protocol](night-lineage-plan.md) specifies coverage, information controls, training and thresholds. The loader follows only directed links visible through the cutoff and leaves missing frames empty. The day feature is a mean of observed fluorescence ratios, without estimating the signal between observations. The code checks the forecast digest before opening any test markers for scoring.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m space_temp.night_lineage
python -m space_temp.night_lineage_score
diff -r results/night/lineage runs/night/lineage
diff -r results/night/lineage-score runs/night/lineage-score
```

[Forecast code](../src/space_temp/night_lineage.py) · [Scoring](../src/space_temp/night_lineage_score.py) · [Cohorts](../results/night/lineage/cohort.csv) · [Training selections](../results/night/lineage/selection.csv) · [Fingerprints](../results/night/lineage/predictions.csv) · [Decisions](../results/night/lineage-score/decision.csv) · [Full summary](../results/night/lineage-score/summary.csv) · [Fields](../results/night/lineage-score/fields.csv) · [Coverage](../results/night/lineage-score/coverage.csv)
