# Freezing predictions from live human stem-cell images

The experiment asks whether a short history of SMAD4 signaling adds information about three later protein stains. All inputs come from the [live tracking records](night-teague.md). The [plan](night-endpoint-plan.md) specifies the test and its success conditions.

## What is known at prediction time?

We trained on August 27, 2021 and reserved September 28, 2022. At each time point the model sees the live image’s cell measurements. Six frames still remain before the last live image. No future track links, fixed staining results or registration flags enter a prediction. The file audit checked completeness and matching before fitting. We [froze forecasts](../results/night/endpoint/predictions.csv) for all eligible cells, regardless of their later registration.

| Live observation window | Training cells eligible | Training cells with stored matches | Training cells with any unique match | Held-out predictions |
| --- | ---: | ---: | ---: | ---: |
| Two hours | 1,509 | 310 | 1,327 | 656 |
| Four hours | 1,241 | 262 | 1,095 | 468 |

Many cells have a unique registration but no stored history reaching the very first live image. We fit one set of models to the stored matches, a second set to all unique matches, and a third to stored matches in the training field closest to the test condition. The test field identities and condition never enter as features. Processing ranks within a field assumes the complete set of eligible cells at the cutoff is visible together.

## What gets compared?

The reference has the current SMAD4 ratio and its local average, together with appearance, location and tracking summaries. The history arm adds seven features of that cell's recent SMAD4 values. These are mean, standard deviation, minimum, maximum, first value, linear trend and difference between the later and earlier halves. Additional arms test how much of the benefit might come from an average, two measurements, nearby cells or unrelated histories. Missing non-reporter inputs are filled with a median within the visible field, or zero for a completely absent feature.

We transform input columns to within-field ranks and train on protein ranks. We test linear ridge regression and two kernels that add a Gaussian similarity to the linear model. Each has six regularization strengths. We select settings for each arm separately by rotating the four training fields as validation data. All three markers have equal weight. The single-field sensitivity reuses the four-field settings.

| Two-hour arm, stored matches | Mean training-validation rank correlation |
| --- | ---: |
| Appearance and tracking without SMAD4 | 0.31901 |
| Current image alone | 0.27548 |
| Tracking and current SMAD4 | 0.32507 |
| Tracking and two SMAD4 readings | 0.32334 |
| Tracking and SMAD4 history | 0.30357 |

These are model-selection scores on training data. The history model does not lead on these fields. We retain it as the primary test arm.

## Reproduce before scoring

Use the [archived live-to-fixed records](night-teague.md). The fingerprints bind every cutoff cell identifier and protein prediction across all nine arms and three source choices. Predictions are serialized to eight decimal places.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_endpoint --data data/teague --out runs/night/endpoint
diff -r results/night/endpoint runs/night/endpoint
```

[Code](../src/space_temp/night_endpoint.py) · [Tests](../tests/test_night_endpoint.py) · [Full training grid](../results/night/endpoint/grid.csv) · [Prediction fingerprints](../results/night/endpoint/predictions.csv)
