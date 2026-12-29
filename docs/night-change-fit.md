# Freeze forecasts of future change

The [plan](night-change-plan.md) asks which nuclei will brighten more than their peers between two future windows. Both windows are later than the last input. We used the [same 17-frame roster](night-spacing-plan.md) as the spacing study. We had previously evaluated brightness at two specific frames in these recordings. This is an exploratory test of a different target.

| Split | Movies | Reporter genes | Eligible nuclei | Scored for training |
| --- | ---: | ---: | ---: | ---: |
| Development | 153 | 85 | 24,889 | 12,791 |
| Held | 45 | 30 | 7,308 | None |

One development movie lacked ten continuously named nuclei with complete outcomes. We fit the models to 152 movies and gave each gene equal total weight. Models forecast all eligible test cells before scoring. At this stage only the development movies provided examples of the future changes.

## What's frozen?

We average three ridge fits and three two-layer neural networks with equal weight per fit. We train seven feature sets. The eighth learned prediction uses the Ordered fit with the past reversed at inference. Two untrained comparisons use the difference between the last and first groups of four earlier readings, and the mean of the 16 earlier readings.

We [fingerprint](../results/night/change/predictions.csv) each recording's ten forecasts, cell names, method names and row order at seven decimal places. This step publishes no cell-level measurements. The raw archive and [metadata snapshot](night-catalog.md) are pinned.

## Reproduce

After [setup](../README.md#run-the-experiments), run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m space_temp.night_change --data data/EPIC-2011.zip
diff -r results/night/change runs/night/change
python -m unittest discover -s tests -p test_night_change.py
```

[Code](../src/space_temp/night_change.py) · [Tests](../tests/test_night_change.py) · [Training coverage](../results/night/change/development.csv)
