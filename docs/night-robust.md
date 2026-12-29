# Should the model worry less about large errors?

**Downweighting unusual cells improved transfer to ten other movies but hurt our original score.** The extra movies still favored the simple average of two readings. No original threshold changed.

We [set the loss rule](night-robust-plan.md) before this run. The model starts at the average of the cell's initial and hour 4 brightness, then adjusts using its depth and the change in distance to the nearest measured position. In the [earlier fit](night-curvature.md), a cell with twice the residual could exert twice the influence. The new fit limits that influence. The constant-weight control reduces the total influence by the same amount without singling out any cell.

## Mean absolute error at hour 8

Both original columns average movies equally. Holding out an entire date excludes that date from training. The transfer columns average recording prefixes equally. Lower is better.

| Rule | Held-out movie | Held-out date | Extra ablation | WKS220 |
| --- | ---: | ---: | ---: | ---: |
| Current | 0.19283 | 0.19283 | 0.19181 | **0.41621** |
| Average of two | 0.15292 | 0.15292 | **0.18186** | 0.42501 |
| Squared loss | **0.14289** | 0.14404 | 0.21500 | 0.42489 |
| Constant weight | 0.14414 | **0.14293** | 0.20901 | 0.42445 |
| Robust loss | 0.14956 | 0.14687 | 0.19564 | 0.42515 |

The new rule missed the original movie goal of 0.14148 and cleared the date limit of 0.15135. It beat neither simple alternative on transfer. Of 112 original forecasts, 56 had scored outcomes. That fraction was 126 of 153 for the additional ablation recordings and 76 of 91 for WKS220. Test labels never set the loss scale. All movies are familiar from earlier development.

## Reproduce

After the [input setup](night-reliability.md#reproduce), run

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m space_temp.night_robust --training data/tracks --data data/perturbations
diff -r results/night/robust runs/night/robust
```

[Code](../src/space_temp/night_robust.py) · [Tests](../tests/test_night_robust.py) · [Decision](../results/night/robust/decision.csv) · [All loss scales and controls](../results/night/robust/summary.csv) · [Folds](../results/night/robust/folds.csv)
