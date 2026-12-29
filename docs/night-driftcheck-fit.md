# Late predictions for a different organoid recording session

The [planned comparison](night-driftcheck-plan.md) already misses the coverage requirement. At frame 59 there are **104 predictions in seven of nine fields**. Only one IWP2 field has eligible tracks. Two fields per condition were required. We keep all nine fields in the audit and the original decision rule intact.

| Condition | Fields with eligible tracks | Predictions |
| --- | ---: | ---: |
| IWP2 | 1 / 3 | 35 |
| CHIR | 3 / 3 | 29 |
| WntCond | 3 / 3 | 40 |

These six forecasts per track are locked before resolving outcomes at frame 79. The shift in field 11 exceeds half the median brightness. Every other field has an absolute shift smaller than 0.04. The leave-one-field check will show how much an unusual shift can affect the result.

After [downloading the additional recordings](night-perturbations.md#reproduce-the-cutoff-audit), run

```sh
python -m space_temp.night_driftcheck --data data/perturbations
diff -r results/night/driftcheck runs/night/driftcheck
```

[Code](../src/space_temp/night_driftcheck.py) · [Tests](../tests/test_night_driftcheck.py) · [Practice coverage](../results/night/driftcheck/history.csv) · [Forecast checksums](../results/night/driftcheck/predictions.csv)
