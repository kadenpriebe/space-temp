# A nonlinear geometry correction helped on three movies and failed to transfer

**The new rule reduced error by 4.05% on the original movies. We wanted 5%.** It improved the date check as well. On ten additional ablation movies it did worse than the average of two readings and worse than using only the latest value.

The [fixed rule](night-curvature-plan.md) starts with the average at hours 0 and 4. It adjusts that forecast using the depth of the tracked cell and the change in distance to the nearest measured position. A nonlinear term lets the correction depend more on training tracks with similar geometry. The rule averages nine settings without selecting among them.

## All comparisons use the same cells

Each entry is mean absolute error at hour 8, in units of the movie's median brightness at hour 4. Lower is better. We check the prior forecasts and sample counts against [the earlier scores](night-reliability.md) before reporting.

| Rule | Hold out movie | Hold out date | Additional ablation | WKS220 |
| --- | ---: | ---: | ---: | ---: |
| Current reading | 0.19283 | 0.19283 | 0.19181 | 0.41621 |
| Average two readings | 0.15292 | 0.15292 | **0.18186** | 0.42501 |
| Linear correction | 0.14471 | 0.14674 | 0.21095 | 0.42524 |
| **Linear and nonlinear correction** | **0.14289** | **0.14404** | 0.21500 | 0.42489 |
| Nonlinear term and intercept alone | 0.14788 | 0.14691 | 0.19176 | 0.42335 |
| Shuffle residuals within training movie | 0.16247 | 0.17359 | 0.19207 | 0.42243 |

The [development goals](night-plan.md) required at most 0.14148 and 0.15135 in the first two columns. The earlier score to beat was 0.14893. Even the lowest individual setting in this grid reached only 0.14156 by movie. We keep the full ensemble as the comparison. Each of the three movies improved over the unadjusted two-reading mean, while only two improved over the linear fit.

The first two columns score 56 tracked cells from 112 eligible at the cutoff. Both give equal weight to each movie. Training excludes the entire test movie or the entire test date, respectively. The final two columns fit only the original three movies and evaluate the 126 and 76 scoreable cells from the additional recordings. The ablation column uses the [original filename grouping](night-weighting.md). Date weighting gave 0.21628 and retained-track weighting gave 0.22528 for the nonlinear ensemble.

The transfer failure matters more for the next experiment than the small development gain. If collected cell positions differ between studies, prediction errors tied to the optics or tracking method may also change. These comparisons cannot tell us whether the correction reflects the tissue or the imaging setup.

## Reproduce

Use the [original and additional data setup](night-reliability.md#reproduce), then run

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_curvature --training data/tracks --data data/perturbations --out runs/night/curvature
```

[Code](../src/space_temp/night_curvature.py) · [Tests](../tests/test_night_curvature.py) · [Summary](../results/night/curvature/summary.csv) · [Every movie and setting](../results/night/curvature/folds.csv)
