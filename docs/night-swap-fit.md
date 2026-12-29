# How close were the substitute cells?

The [plan](https://github.com/kadenpriebe/space-temp/commit/38d5a2c75137276f493054ef2b67d8f2c40d73e5) asks whether a nearby cell's signaling history could substitute for a cell's own. We repeated the [hour 24 forecast](night-visit.md) in the same two test wells. We kept the ordinary tracking information and the current SMAD4 measurements of the cell and its neighbors. Only the earlier SMAD4 summaries changed.

For each of the 288 eligible cells we assigned a donor from a different starting family in the same field. Every donor supplied one history. We used the same assignments for the model with dense readings and the model with five visits.

## How similar were the cells before follow-up?

Each number in the first four columns is an average gap. Smaller is better. The last column counts how often a match met all three limits from the plan.

| Assignment | Distance | Current SMAD4 | Tracking | Neighborhood | Close on all three |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original three-feature match | 0.303 | 0.091 | 0.350 | 0.328 | 14.9% |
| Local match | 0.119 | 0.102 | 0.323 | 0.196 | 43.8% |
| Random, 99 assignments pooled | 0.342 | 0.337 | 0.398 | 0.375 | 2.7% |
| Local match, closer half of each field | 0.085 | 0.088 | 0.289 | 0.173 | 71.0% |

Distance is a fraction of the diagonal of the box enclosing all visible nuclei in the field. Other gaps are in within-field ranks scaled to run from zero to one. Tracking and neighborhood gaps use the root mean square over 20 and three features respectively. The three limits were distance at most 0.25, current SMAD4 gap at most 0.15, and tracking gap at most 0.35.

**The local matches improved proximity and tracking at a small cost in current signal balance.** Just 126 of 288 cells met all three limits. The separate closer half contains 145 cells because we rounded up in each field. It is defined by total matching cost and includes some cells outside these limits.

## What was frozen?

The [assignment fingerprints](../results/night/swap/assignments.csv) cover the recipient, donor, family identifiers and closer-half membership. The [forecast fingerprints](../results/night/swap/predictions.csv) cover 206 predictions per cell for each marker. Five controls matched the [earlier fingerprints](../results/night/visit/predictions.csv) exactly. The model fitted the 2021 labels once per input set and made all predictions before checking follow-up on the 2022 date.

## Reproduce

After [setup](../README.md#run-the-experiments) run the commands below. The [loader](night-teague.md) verifies both recording files.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m space_temp.night_swap --data data/teague
for file in assignments balance predictions
do
    diff "results/night/swap/$file.csv" "runs/night/swap/$file.csv"
done
python -m unittest discover -s tests -p 'test_night_swap.py'
```

[Code](../src/space_temp/night_swap.py) · [Tests](../tests/test_night_swap.py) · [Field balance and upper percentiles](../results/night/swap/balance.csv)
