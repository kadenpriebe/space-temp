# Lock the same five-image comparisons in both directions

The [two-way check](night-reverse-plan.md) uses the [archived Teague movies](night-teague.md). We kept the same hour 24 cutoff and fit one fresh model per schedule on one date at a time. Only a model's training date supplied its labels. Both dates have been studied before, and each date is used for both training and testing across the two separate fits.

| Training date | Labeled training cells | Forecast date | Eligible cells | Families | Slots |
| --- | ---: | --- | ---: | ---: | ---: |
| Aug 27, 2021 | 263 | Sep 28, 2022 | 288 | 146 | 18 |
| Sep 28, 2022 | 193 | Aug 27, 2021 | 410 | 289 | 12 |

For each direction, 495 schedules plus Current and Burst give 497 sets of predictions. In the tables, `00_06_12_18` denotes the primary schedule, with an additional image at hour 24. Both runs reproduced the [earlier fingerprints](night-burst-fit.md) for Current, Burst and the previous four selected times on the 2022 date. We locked 994 forecast sets and 4,970 field-level lists of ranked families. The complete-observation flag in each forecast fingerprint is kept for compatibility and never selects families or enters the model.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m space_temp.night_reverse --data data/teague
diff -r results/night/reverse runs/night/reverse
```

[Code](../src/space_temp/night_reverse.py) · [Tests](../tests/test_night_reverse.py) · [Prediction fingerprints](../results/night/reverse/predictions.csv) · [Family fingerprints](../results/night/reverse/choices.csv)
