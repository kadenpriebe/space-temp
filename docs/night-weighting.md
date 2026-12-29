# Who benefits from a second reading?

**The answer changes with the unit we give equal weight.** Averaging hours 0 and 4 reduced forecast error by 5.19% for the average filename group. It increased error by 8.05% for the average scored track. Both calculations use exactly the same predictions and 126 tracked cells in ten movies.

This check was added after scoring. The [original decision rule](night-plan.md) required a reduction of at least 5% overall and a positive change in both conditions under filename grouping. The [locked result](night-holdout.md) cleared that threshold. None of the three other weighting rules met both requirements.

| Equal weight per | Units | Current MAE | Two-reading MAE | Error reduction | Ablation alone | Ablation with palbociclib |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Filename prefix | 8 | 0.19181 | 0.18186 | +5.19% | +0.88% | +15.24% |
| Recording date | 7 | 0.19032 | 0.18121 | +4.79% | −0.74% | +15.24% |
| Movie | 10 | 0.18472 | 0.18364 | +0.59% | −4.83% | +12.23% |
| Scored track | 126 | 0.17286 | 0.18677 | −8.05% | −16.12% | +7.89% |

Mean absolute error (MAE) measures the gap between a forecast and the hour 8 reading in units of the movie’s hour 4 median. Lower is better. The final three columns show the percentage reduction relative to the current reading alone. Negative values mean the two-reading forecast did worse.

## Why the sign changes

Mean error fell for the three scored tracks in `rnd432` and rose for the 34 in `rnd420`. Each prefix gets one vote in the original test. Weighting movies by their scored track counts gives `rnd420` over eleven times as much influence as `rnd432`. For date weighting, `rnd432` shares a session with `rnd423`.

Leaving out one prefix at a time gave reductions ranging from **−2.51%** without `rnd384` to **+11.12%** without `rnd420`. Only dropping `rnd384` reversed the direction under prefix weighting. These are checks on how much each group influenced the result.

The 126 cells share movies and acquisition conditions. They cannot count as 126 independent experiments. The two conditions were recorded in different years. Their differences cannot establish a treatment effect. All comparisons still exclude 27 tracks without a scoreable future and keep the WKS220 recordings separate.

## Reproduce

Run from the repository root using the [published movie means](../results/night/holdout/movies.csv) and [reference scores](../results/night/holdout/summary.csv). No raw data or fitting is needed.

```sh
python -m space_temp.night_weighting --out runs/night/weighting
```

For each prefix or date, average the movie errors first, then weight groups equally. For movie weighting, average the movie errors directly. For track weighting, multiply each movie mean by its retained track count and divide the sum by the total retained count. Compute the reduction from the two resulting mean errors within each comparison. The script verifies the published prefix and date results, including both condition-specific prefix scores, allowing for rounding in the source tables.

[Code](../src/space_temp/night_weighting.py) · [Tests](../tests/test_night_weighting.py) · [All comparisons and omissions](../results/night/weighting/summary.csv)
