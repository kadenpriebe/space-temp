# Telling families apart was easier than telling relatives apart

At hour 24, two cells can share an ancestor from the start of the movie. Which one's descendants will have more of a particular protein when the culture is stained? We compared the same [locked predictions](night-swap-fit.md) two ways.

- **Between families**, compare the average prediction for each family with the measured average, then ask which of two families ranks higher within a field.
- **Within a family**, ask which of two related cells will have descendants with higher average protein rank. They may be cousins or more distant relatives.

## How often did the model get the order right?

| Inputs | Between families | Within a family |
| --- | ---: | ---: |
| Tracking | 59.3% | 54.3% |
| Tracking and current reporter | 57.9% | **60.3%** |
| Add the cell's dense signaling history | 64.2% | 58.8% |
| Substitute a nearby cell's dense history | 54.9% | 58.3% |
| Add the cell's five scheduled readings including current | **66.2%** | 58.5% |
| Substitute a nearby cell's earlier scheduled readings | 53.3% | 61.3% |

Each row uses the same human stem-cell movies, with measurements of ISL1, SOX2 and NANOG in registered descendants. These percentages are pairwise ordering accuracy. They differ from the [whole-field correlations](night-swap.md). A tie in prediction earns half credit. We omit ties in the measured outcome.

History helped compare families on average. Within families, neither history model gained the [required three percentage points](night-family-plan.md) over both Current and the matched substitute. The dense model trailed Current in both wells. Its within-family score rose for ISL1 and fell for the other two proteins relative to Current.

## How much evidence is there?

| Test well | Families with two eligible cells | Families with two outcomes | Possible pairs | Pairs with outcomes |
| --- | ---: | ---: | ---: | ---: |
| 1 | 70 | 45 | 195 | 90 |
| 2 | 17 | 10 | 30 | 16 |
| **Total** | **87** | **55** | **225** | **106** |

One measured SOX2 comparison tied. Each family gets equal weight within its well for that marker if it has any informative comparisons. We average the two wells and three markers equally. For the between-family comparison we average pairs within each field, then fields in each well, then wells and markers. This second comparison includes families with only one scored cell. It also averages away some variation. The two columns describe different tasks.

With all within-family pairs weighted equally, five readings scored 62.1% versus 58.7% for Current. Large families contribute many overlapping pairs that way. Restricting to uninterrupted paths left just five families with two measured branches in the second well, below the required ten. This sensitivity check was inconclusive.

A useful follow-up would keep independently recorded wells separate and retain both branches of a family through the final stain. A gain across families cannot tell us whether the model can distinguish two cells that inherited much of the same history.

## Reproduce

After the [cell history setup](night-swap-fit.md), the program verifies the forecasts and assignments before resolving endpoints. Only aggregate scores and coverage counts are saved.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m space_temp.night_family --data data/teague
diff -r results/night/family runs/night/family
```

[Code](../src/space_temp/night_family.py) · [Tests](../tests/test_night_family.py) · [Decision](../results/night/family/decision.csv) · [Scores and omissions](../results/night/family/summary.csv) · [Family coverage](../results/night/family/coverage.csv) · [Counts by protein](../results/night/family/counts.csv)
