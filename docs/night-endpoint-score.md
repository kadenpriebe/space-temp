# What did a live movie tell us about a later protein stain?

**Tracking the cells helped. Extra SMAD4 readings over the last two hours did not improve the main prediction.** We trained on one recording date and predicted three protein stains in cells from a different date. A single live image scored 0.181. Adding information about how the cells moved and looked over time raised the score to 0.382. Giving the model the earlier SMAD4 measurements as well scored 0.374.

The published [plan](night-endpoint-plan.md) and [forecast fingerprints](https://github.com/kadenpriebe/space-temp/commit/973f2291361b82363d9a6533fce08c65b6adc2b5) preceded scoring. The [source study](night-teague.md) tracked human stem cells and registered them to a final stained image. This gives the test a separate molecular endpoint. The task is ranking protein levels within a field, not classifying a cell's fate.

## Same 249 cells, different live measurements

We stop one hour before the last live frame. The exact additional delay before fixation is unknown. Values are Spearman correlations for each marker, averaging the three fields of each well and then the two wells equally. Higher is better.

| Available measurements | ISL1 | SOX2 | NANOG | Mean |
| --- | ---: | ---: | ---: | ---: |
| Single image including current SMAD4 | 0.037 | 0.258 | 0.247 | 0.181 |
| Appearance and tracking without SMAD4 | 0.225 | 0.456 | 0.423 | 0.368 |
| Tracking and current SMAD4 | 0.281 | 0.419 | 0.445 | **0.382** |
| Tracking and two SMAD4 readings | 0.295 | 0.417 | 0.445 | 0.386 |
| Tracking, current SMAD4 and the two-hour average | 0.289 | 0.414 | 0.451 | 0.385 |
| **Tracking and SMAD4 history** | **0.257** | **0.412** | **0.452** | **0.374** |
| Reassign earlier histories among similarly bright cells | 0.217 | 0.436 | 0.439 | 0.364 |
| Also include neighbors' SMAD4 histories | 0.197 | 0.411 | 0.450 | 0.353 |

The reference and history models had the same information about H2B fluorescence, position, shape, movement and density. H2B is itself a fluorescent measurement. This is not an experiment with ordinary brightfield images. Each arm selected its own model settings on the training date.

- **History missed.** We required a gain of 0.030, positive results in both wells and improvement on at least two proteins. The mean difference was −0.008. Only NANOG improved. The reference scored 0.490 and 0.274 in the two wells. History scored 0.476 and 0.271.
- **Pairing passed its narrower check.** Correct histories beat reassigned histories by 0.010 overall. Disrupting a feature can hurt an already fitted prediction rule even when dropping that feature would yield a stronger model. Here both rules were trained separately.
- **Dense and spatial measurements missed.** The history model lost to two readings by 0.012 and adding earlier neighbor measurements reduced the history score by 0.021. Neither cleared its required gain of 0.020.

## Who was left out?

Of 656 eligible cells at the forecast time, 47 branched, 40 had an interrupted path and 15 lacked a registration. Another 305 had a direct match but fell outside the authors' stored histories. This left 249 cells in the primary test, with 201 in the first well and 48 in the second. The smallest field had just nine. These fields are not independent donors.

| Training set | Test set | Scored | Single image | Tracking and current SMAD4 | Tracking and history |
| --- | --- | ---: | ---: | ---: | ---: |
| Stored matches | Stored matches | 249 | 0.181 | 0.382 | 0.374 |
| Stored matches | All unique matches | 554 | 0.295 | 0.434 | 0.431 |
| All unique matches | All unique matches | 554 | 0.426 | 0.525 | 0.520 |
| One similar training condition, stored matches | Stored matches | 249 | 0.146 | 0.291 | 0.299 |

The larger roster changes the absolute score substantially, while the comparison between tracking and molecular history is close in each case. The last row uses a single training field with settings taken from the full training date. This sensitivity has a small gain in the opposite direction.

## Would four hours help?

We compared the two windows on the same 192 stored matches with four-hour coverage. The two-hour history prediction scored 0.390 and the four-hour history scored 0.398. Tracking with only current SMAD4 scored 0.376 and 0.423, respectively. Both training histories and the training cell roster change. This comparison cannot isolate the effect of time alone. The [24-hour study](night-lineage-plan.md) separately includes earlier ancestors.

The results concern one signaling reporter, three endpoints and one held-out date. They do not rule out other times, signals or tissues. They also leave open how much of the tracking result reflects shared staining, cell size or acquisition effects.

## Reproduce

The scorer refits the [locked models](night-endpoint.md), verifies every prediction fingerprint and only then resolves test markers.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_endpoint_score --data data/teague --out runs/night/endpoint-score
```

[Code](../src/space_temp/night_endpoint_score.py) · [Tests](../tests/test_night_endpoint_score.py) · [Decisions](../results/night/endpoint-score/decision.csv) · [Summary](../results/night/endpoint-score/summary.csv) · [Fields](../results/night/endpoint-score/fields.csv) · [Wells](../results/night/endpoint-score/wells.csv) · [Markers](../results/night/endpoint-score/markers.csv) · [Track losses](../results/night/teague/pairs.csv)
