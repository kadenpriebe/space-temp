# Did an earlier reading help in live embryos?

**Carrying the latest reading forward did slightly better.** In nine *C. elegans* embryo movies, the two-reading average had 0.9% higher mean absolute error than using the current signal alone. Pairing each cell with its own history helped substantially compared with using another cell’s history. That comparison alone would have overstated the value of a second measurement.

We [fixed the rules and predictions](https://github.com/kadenpriebe/space-temp/commit/40519d178d5f358f43d099d10c86004e5e1d5c79) before checking which cells had a recorded signal about six minutes later. The [test](night-worm.md) required at least 5% lower error than both carrying forward and shrinking toward the current median, plus a win over both on four of five dates. The two-reading average won on **two dates** and missed the overall requirement.

## What we saw

Lower error is better. The first column measures absolute error relative to the spread of the reporter signal at the cutoff. We divide each embryo’s error by the difference between its 75th and 25th percentiles. We then average embryos within each date and give the five dates equal weight.

| Forecast | Normalized error | Original signal units |
| --- | ---: | ---: |
| Repeat the current reading | **0.77017** | **258.47** |
| Average previous and current readings | 0.77703 | 258.52 |
| Average current reading with the median of the current frame | 1.12575 | 371.97 |
| Average current reading with four neighbors’ mean | 1.04927 | 350.10 |
| Average current reading with a randomly reassigned earlier reading | 1.65797 | 567.83 |

The average over two readings reduced error by 31% relative to shrinking toward the current frame median. Keeping the current reading unchanged was still enough to match that forecast on average. A nearly equal score does not establish that the two methods are equivalent.

| Acquisition date | Embryos | Cells scored / forecast | Current only | Two readings | Median shrinkage |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2024-10-09 | 2 | 235 / 334 | **0.7640** | 0.8013 | 1.0198 |
| 2024-10-10 | 2 | 318 / 344 | 0.7945 | **0.7802** | 1.1920 |
| 2024-11-07 | 2 | 308 / 323 | **0.6493** | 0.6687 | 0.9185 |
| 2024-11-08 | 2 | 270 / 333 | **0.8319** | 0.8820 | 1.4544 |
| 2025-04-19 | 1 | 149 / 179 | 0.8112 | **0.7529** | 1.0441 |

## How much could missing cells change this?

Of 1,513 cells eligible for forecasts, 1,280 retained a continuous identity through the target. The other **233** lost that identity at some point, which can happen after a cell division or a tracking interruption. We never assigned a daughter’s signal to its parent.

Assume for this check that every missing cell had a meaningful future signal. The [paired error bounds](night-worm.md) then put the possible gain over carrying forward between **−0.08832 and +0.07948** in normalized units. Either method could win. The gain over median shrinkage stayed positive, from +0.14176 to +0.45013.

The movies are a different reporter, organism and timescale from the [intestinal organoid forecast](night-freeze.md). These results limit what we can say about averaging two frames. They leave open whether a model that uses the direction of change, developmental stage or longer history could help.

## Reproduce

From a checkout with the [package installed](../README.md#run-the-experiments), run these commands. The scorer compares regenerated [forecast fingerprints](../results/night/worm/predictions.csv) with the committed versions before reading follow-up signals.

```sh
python -m space_temp.night_worm --data data/worm --out runs/night/worm
python -m space_temp.night_worm_score --data data/worm --out runs/night/worm-score
```

[Source](../src/space_temp/night_worm_score.py) · [Tests](../tests/test_night_worm_score.py) · [Nine embryos](../results/night/worm-score/movies.csv) · [Five dates](../results/night/worm-score/dates.csv) · [Overall results](../results/night/worm-score/summary.csv) · [Data and attribution](night-worm.md#source-and-credit)
