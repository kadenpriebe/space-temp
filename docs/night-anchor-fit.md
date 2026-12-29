# Test a five-image schedule at an earlier stage

The [first comparison](night-spacing-score.md) suggested that four recent images and one much earlier image might capture most of the value of 17. We fixed the schedule and the [decision rules](https://github.com/kadenpriebe/space-temp/commit/8996ce43655caf967a77a8c4b7766e5de484b323) before training at a different stage in the same movies.

## What the model sees

Stop each recording the first time at least 100 named nuclei are visible. Call this frame 0. For every nucleus with a continuous name since frame −16, predict how bright it will be at frame +4, then fit a separate model for frame +8.

| Schedule | Images given to the model |
| --- | --- |
| Snapshot | 0 |
| **Five with an early reading** | **−16, −3, −2, −1, 0** |
| Dense | Every frame from −16 through 0 |
| Five consecutive | −4, −3, −2, −1, 0 |
| Five evenly spaced | −16, −12, −8, −4, 0 |
| Four recent | −3, −2, −1, 0 |

Every row uses the same 17 input slots. We give each model a separate copy of the same network and train it on its own schedule. Unused slots contain zeros. Each visible slot includes fluorescence, its rank, size, position, lineage group and neighborhood information. All methods assume continuous tracking. Our controls also permute the earlier observations, fill the gaps by interpolation, shrink the network input to five slots or average the raw readings.

## Who contributed data?

The [stage screen](../results/night/anchor/stages.csv) counted continuous names across 13 candidate stages using only the 153 training recordings. At 100, the most tracks survived four frames. We kept the [original split](night-catalog.md), so the recordings had to reach the 200-nucleus stage to enter the study. This comparison tests a different part of the same recordings.

| Split | Genes | Movies | Names at cutoff | Five-frame histories | Seventeen-frame histories |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 85 | 153 | 15,376 | 13,984 | 8,644 |
| Reserved | 30 | 45 | 4,517 | 4,131 | 2,449 |

Only the last column enters the comparison, including for the snapshot. We recorded forecasts for all 2,449 eligible nuclei before checking later visibility. Each recording contains an individual reporter. The 30 test genes were observed in separate experiments.

## Calibration and lock

We withheld training genes in [four groups](../results/night/anchor/folds.csv) and predicted each group from the other eligible recordings. We excluded shared strains and recording dates. These forecasts gave us a diagnostic linear correction for predicted changes and a symmetric error interval intended to cover 80% of outcomes. Coverage and errors give each gene equal weight after averaging cells within a recording and recordings within a gene. The primary comparisons use the original forecasts.

The table gives uncalibrated development errors. Each gene's validation forecast comes from a model trained without that gene. Units are interquartile ranges of brightness at the cutoff. Lower is better.

| Frames ahead | Tracks scored | Genes scored | Snapshot | Five with an early reading | Dense |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 7,294 | 85 | 0.61397 | 0.58523 | 0.60894 |
| 8 | 4,522 | 84 | 0.77567 | 0.73956 | 0.77438 |

The [plan](night-anchor-plan.md) specifies conditions for recovering the dense gain, passing a robustness check and separately testing whether the chosen timing matters. The fingerprints cover all 18 forecasts for each test recording, including the calibrated variants. Reproduction requires both leads and all calibration values to match before scoring.

## Reproduce

Follow [setup](../README.md#run-the-experiments) and use the [same software versions](night-atlas-fit.md#reproduce) for the seven-decimal forecast fingerprints. From the repository root run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m space_temp.night_anchor_stage --data data/EPIC-2011.zip
python -m space_temp.night_anchor --data data/EPIC-2011.zip
diff -r results/night/anchor runs/night/anchor
python -m unittest discover -s tests -p test_night_anchor.py
```

[Stage code](../src/space_temp/night_anchor_stage.py) · [Training code](../src/space_temp/night_anchor.py) · [Tests](../tests/test_night_anchor.py) · [Track counts](../results/night/anchor/history.csv) · [Development follow-up](../results/night/anchor/development.csv) · [Calibration](../results/night/anchor/calibration.csv) · [Four-frame forecasts](../results/night/anchor/lead4.csv) · [Eight-frame forecasts](../results/night/anchor/lead8.csv)
