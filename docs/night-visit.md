# Can five reporter images recover the value of a dense movie?

**Five visits at hours 2, 14, 16, 20 and 24 passed the planned test.** With almost 18 hours left in the test movie, the model scored **0.385** at ranking later protein measurements. One current reporter image scored 0.290. Using all available earlier readings in the same model scored 0.370.

The result depends on which cells have usable follow-up. Among cells with an uninterrupted path to a registered descendant, the five-visit score fell to **0.222** and the dense model scored **0.332**. The evidence supports testing sparse schedules in fresh wells. It leaves the best timing and the need for dense sampling open.

## What did we measure?

In [Teague et al.’s stem-cell movies](night-teague.md), we kept ordinary tracking throughout, including movement, appearance, nearby cell density and divisions. We varied how often we read the SMAD4 signal. Each current cell received a prediction of its registered descendants’ average ranks for ISL1, SOX2 and NANOG after fixation. We scored Spearman correlation within each field and marker, then averaged fields within each well, both wells and all markers equally.

We [planned the comparison](night-visit-plan.md), [searched 793 schedules on the first date](night-visit-fit.md) and [froze the predictions](https://github.com/kadenpriebe/space-temp/commit/347999de494f7f3a88ac3a01c7b73e0beaf1e4c9) before scoring the second date. These are new comparisons on two familiar wells. At hour 24, 288 cells qualified, 193 could be scored and their targets used 367 registered descendants.

## How many readings helped?

| Reporter visits | Selected hours | Even spacing | Selected | Selected times, raw readings | Recovery |
| ---: | --- | ---: | ---: | ---: | --- |
| 2 | 20, 24 | 0.304 | 0.341 | 0.336 | Miss |
| 3 | 14, 20, 24 | 0.306 | 0.358 | 0.345 | Miss |
| 4 | 14, 16, 20, 24 | 0.342 | 0.394 | 0.385 | Pass |
| **5** | **2, 14, 16, 20, 24** | **0.327** | **0.385** | **0.402** | **Pass** |

Using ordinary tracking alone scored 0.230. Adding the current reporter and the simple mean of earlier readings scored 0.326. The main comparison feeds the model the current image plus the mean and four successive interval averages reconstructed from earlier visits. Even spacing uses that same representation. The raw comparison gives each earlier reading directly. Each schedule costs the stated number of **reporter images**. Dense tracking is still required.

The primary five-visit test required a score of at least 0.30, gains over both tracking and the current reporter, and recovery of at least 75% of the dense gain with a deficit no larger than 0.020. Four visits also passed, and nine of 32 random five-visit schedules scored higher than the selected five. Moving all four earlier visits 30 minutes earlier or later gave 0.392 and 0.388. Replacing those earlier summaries with a different starting family’s measurements matched on current signal, H2B and division count gave 0.159. The results provide more support for retaining each cell's history than for any exact timetable.

## Which results held up?

- **Model settings.** Selected five beat Current at all 14 shared settings, even spacing at 11 and dense interval averages at seven. We used the [original shared setting](night-horizon.md) for the main test. Under the earlier separate tuning rules, dense interval averages scored 0.453 and the spatial model scored 0.518. The 0.385 result cannot establish that five visits match all dense models.
- **Timing.** The selected schedule beat even spacing by 0.109 in well 1 and just 0.007 in well 2. Omitting one 11-cell field reversed the overall timing advantage from +0.058 to −0.018. The gain over Current stayed positive after every single-field omission.
- **Missing data.** Requiring every reading used by the selected and even schedules left 187 cells and a five-visit score of 0.389. Switching eligibility to prior tracking coverage and current SMAD4 gave the same test roster and scores. We checked that erasing unscheduled earlier SMAD4 did not change those sparse inputs.
- **Families.** With the same 109 starting families and terminal targets at every cutoff, selected five scored 0.410 versus 0.193 for Current and 0.311 for dense history.

### Why did uninterrupted follow-up change the answer?

The middle row is a retrospective check. We first restrict the forecast population, keeping each cell’s original target. We then remove descendants reached through gaps.

| Cells scored at hour 24 | Cells | Descendants | Current | Even five | Selected five | Dense |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Any registered descendant | 193 | 367 | 0.290 | 0.327 | 0.385 | 0.370 |
| At least one continuous path, original targets | 108 | 216 | 0.182 | 0.298 | 0.230 | 0.356 |
| Same cells, continuous paths only | 108 | 165 | 0.156 | 0.283 | 0.222 | 0.332 |

The reversal already appears when the 85 cells without continuous follow-up leave the comparison. Restricting the remaining cells’ targets to uninterrupted descendants changes the scores less. One field has only five cells left. Both the selected population and tracking uncertainty matter.

### Does the signal distinguish relative marker levels?

As a [separate diagnostic](night-fate.md), subtract the frozen NANOG forecast from the ISL1 forecast. For each eligible cell, score this against its descendants’ mean within-field percentile of measured log ISL1/NANOG. Current scored 0.243, selected five 0.380 and dense history 0.370. After removing linear associations with mean descendant DAPI and nuclear area ranks from both sides at scoring, they scored 0.186, 0.317 and 0.308. No fixed stain entered the forecasts. The adjusted score is unavailable for the stricter roster because a field has fewer than six units. These associations cannot establish fate commitment.

## Does the timing transfer to longer forecasts?

The same visit fractions were applied at every cutoff, with a fresh fit on the first date. Earlier cutoffs leave more time until the end of imaging. The eligible populations also change.

| Hours observed | Current | Even five | Selected five | Dense | Recovery |
| ---: | ---: | ---: | ---: | ---: | --- |
| 12 | 0.105 | 0.126 | 0.092 | 0.124 | Inconclusive |
| 18 | 0.171 | 0.155 | 0.205 | 0.190 | Inconclusive |
| 24 | 0.290 | 0.327 | 0.385 | 0.370 | Pass |
| 30 | 0.110 | 0.257 | 0.318 | 0.275 | Pass |

At 12 and 18 hours the dense gain was below 0.030, too small to interpret recovery under the plan. At 18 hours the selected schedule beat even spacing in only one well.

## Reproduce

Run after [installation](../README.md#run-the-experiments). The [scorer](../src/space_temp/night_visit_score.py) reruns training and verifies all forecast fingerprints before resolving test markers. It checks the original horizon scores and population counts. Blank scores flag an inconclusive comparison.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_visit_score --data data/teague --out runs/night/visit-score
diff -r results/night/visit-score runs/night/visit-score
python -m unittest discover -s tests -p 'test_night_visit*.py'
```

[Planned tests](../results/night/visit-score/decisions.csv) · [Robustness rule](../results/night/visit-score/robust.csv) · [Curves](../results/night/visit-score/curve.csv) · [Fields](../results/night/visit-score/fields.csv) · [Shared settings](../results/night/visit-score/grid.csv) · [Original settings](../results/night/visit-score/prior.csv) · [Random schedules](../results/night/visit-score/random.csv) · [Tracking roster](../results/night/visit-score/tracking.csv) · [Tracking fields](../results/night/visit-score/tracking_fields.csv) · [Omissions](../results/night/visit-score/omissions.csv) · [Follow-up](../results/night/visit-score/follow_up.csv) · [Ratio](../results/night/visit-score/ratio.csv) · [Ratio fields](../results/night/visit-score/ratio_fields.csv)
