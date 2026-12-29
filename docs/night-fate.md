# Can tracking distinguish a change in marker balance from a brighter nucleus?

**Tracking helped rank ISL1 relative to NANOG.** For two cells in the same field with similar DNA stain intensity and nuclear area, a single image picked the cell with the higher ISL1/NANOG ratio **58.1%** of the time. Adding two hours of appearance and movement raised this to **63.6%**. Adding the SMAD4 signal history gave **63.3%**.

This retrospective check reuses [frozen predictions](night-endpoint.md) from [Teague et al.’s human stem-cell recordings](night-teague.md). The forecast cutoff precedes the final live image by one hour. The original [history test](../results/night/endpoint-score/decision.csv) missed its [target](night-endpoint-plan.md). We developed these diagnostics after seeing its scores. They test marker balance. They cannot establish a cell’s ultimate fate or explain why the markers change.

## Why compare two stains?

If a cell looks twice as bright in every channel, dividing ISL1 by NANOG cancels the shared multiplier. The [study's analysis](https://github.com/idse/BMPintegral/blob/a1e30191aec6373194c8609f1a342915e8c8c773/figures/single_cell_history_analysis/analyzeSingleCellHistories.m#L302-L314) also uses this ratio. Our models predict ranks, so we subtract the frozen NANOG score from the frozen ISL1 score. We correlate this difference with the measured log ratio. We never fit a ratio predictor or use a fixed stain as an input.

| Cells used for training and scoring | Measure | Snapshot | Tracked | Tracked plus SMAD4 history |
| --- | --- | ---: | ---: | ---: |
| Stored histories, 249 test cells | Original three-marker mean | 0.181 | 0.382 | 0.374 |
| | ISL1/NANOG | 0.169 | 0.379 | 0.371 |
| | Ratio adjusted for DAPI and area | 0.031 | 0.182 | 0.185 |
| All registered, 554 test cells | Original three-marker mean | 0.426 | 0.525 | 0.520 |
| | ISL1/NANOG | 0.446 | 0.543 | 0.538 |
| | Ratio adjusted for DAPI and area | 0.239 | 0.368 | 0.367 |

Both snapshot and tracked models see current SMAD4 and nearby cells. Removing all SMAD4 inputs from tracking yielded ratio scores of 0.420 for stored histories and 0.509 for all registered cells. Every model used the same eligibility rule, which required 13 observed SMAD4 readings.

The broader roster includes the 249 stored histories. Each score averages within-field Spearman correlations over fields within each well, then over two wells on a single test date. All six fields improved on the ratio in both comparisons of tracked against snapshot. Omitting the nine-cell fourth field cut the stored gain from 0.210 to 0.099. The broader gain ranged from 0.087 to 0.105 when omitting any one field.

## How much could imaging explain?

The tracked ratio forecast correlated **−0.610** with the nuclear DNA stain DAPI in the broader roster. To probe this overlap, we removed linear associations with DAPI and fixed nuclear area from both forecast and measured ranks **only at scoring**. The adjusted ratio scores fell, and tracking still improved both comparisons.

We then ordered pairs of registered cells by their ratio predictions. Each row uses the models trained on all registered training cells.

| Pair within a test field | Pairs | Snapshot | Tracked | Tracked plus SMAD4 history |
| --- | ---: | ---: | ---: | ---: |
| Different observed founders | 28,966 | 66.0% | 69.3% | 69.2% |
| Different founders, similar DAPI and area | 1,698 | 58.1% | 63.6% | 63.3% |
| Same observed founder | 424 | 47.2% | 55.8% | 55.2% |

Matching required both measurements to differ by at most ten percentile points. It retained 534 distinct cells. Tracking improved matched accuracy in every field. Each field contributes equally within its well, and ties in predictions count half. Pairs reuse cells, and the same-founder counts range from 8 to 140 per field. These are descriptive results. DAPI, size and tracking can reflect cell cycle as well as imaging. The ratio can retain channel-specific background. Adjusting for later measurements cannot isolate a causal effect.

## What did the extra frames add?

The original snapshot and tracked models used different regression settings. For a closer comparison, we kept the tracked model's settings and replaced all tracking columns with zeros in training and testing. The resulting snapshot scored **0.308** on the original stored task, reducing the apparent gain there from 0.201 to **0.074**. For all registered cells it scored **0.427**, leaving a gain of **0.098**. Tracking beat both the original-width and zero-padded snapshots on the original and ratio scores at each of the 18 shared settings.

We refit every subset of four tracking feature groups on the first date. Averaging each group's contribution over all 24 orders of addition gives the following breakdown of the original three-marker score.

| Tracking group | Stored | All registered |
| --- | ---: | ---: |
| Movement | +0.055 | +0.044 |
| H2B nuclear intensity | −0.034 | +0.028 |
| Nuclear shape and depth | +0.045 | +0.023 |
| Neighbor spacing | +0.008 | +0.003 |

These contributions depend on how correlated features share information. They do not measure biological effects.

## Who could be scored?

The registered model's ratio gain persisted in the 305 additional cells outside the stored histories (+0.118), in 319 registered representatives chosen by lowest eligible cell ID per observed founder (+0.135) and in 537 cells whose 12 input links joined mutual nearest neighbors (+0.105). This last check favors slower cells. Of 656 forecasts, 102 lacked usable outcomes. The tracked ratio score distinguished retained from lost cells with an area under the ROC curve of 0.576. Missing outcomes could still bias the result.

## Reproduce

Run from the repository root after [installation](../README.md#run-the-experiments). The [Teague loader](night-teague.md) fetches and verifies the two pinned files. The [analysis](../src/space_temp/night_fate.py) verifies the forecast fingerprints for both time windows and reproduces the original two-hour marker scores. All refits use only the earlier date’s labels.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_fate --data data/teague --out runs/night/fate
python -m unittest discover -s tests -p 'test_night_fate.py'
```

- [Scores](../results/night/fate/summary.csv), [wells](../results/night/fate/wells.csv), [fields](../results/night/fate/fields.csv) and [field omissions](../results/night/fate/omissions.csv) distinguish training source from scoring roster. Modes single, reference, history and appearance mean snapshot, tracked, tracked with SMAD4 history and tracked without SMAD4. The three part columns split the original mean along orthogonal rank directions for common signal, ISL1 against both other markers and SOX2 against NANOG. Additional adjustments separately control DAPI, current H2B and area, recorded division timing and prior-day coverage, or image position.
- [Pair accuracy](../results/night/fate/pair_summary.csv), [pair counts by field](../results/night/fate/pairs.csv), [coverage](../results/night/fate/coverage.csv) and [selection](../results/night/fate/selection.csv) document who contributed.
- [Matched settings](../results/night/fate/grid.csv), [feature subsets](../results/night/fate/subsets.csv) and [contributions](../results/night/fate/attribution.csv) report every retrospective ablation.
