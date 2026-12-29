# Two cells look alike now. Which will be brighter later?

**In the three original organoid movies, the cell that started brighter usually finished brighter.** Using the average of the first and current reading picked the brighter cell at hour 8 about 73% of the time. Using the current reading alone scored 48%. Only **24 of 149** candidate pairs had two observable outcomes. The advantage shrank to one percentage point in ten additional movies.

We tested the [opening example](../README.md) with a [matching rule](night-matched-plan.md) set before forming the outcome comparisons. We had already studied the overall errors on these recordings.

## What counts as a match?

Compare cells in the same movie. At hour 4 their readings differ by at most one tenth of the movie’s median brightness. At hour 0 they differed by at least twice that amount. Pick the pairs first, then look for outcomes. Every qualifying pair enters, so one cell can belong to several pairs. A tied prediction gets half a point.

We applied the same idea to a second organism. In [EPIC worm embryos](night-spacing-score.md), the first and present readings are 16 frames apart. The unit is the interquartile range at the present frame. The forecast looks four or eight frames ahead. Those times cannot be equated with hours in an organoid.

| Study | Scorable pairs / eligible | Distinct scored cells | Current | Average two | Continue trend | Average last five |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original organoids | 24 / 149 | 36 | 48.0% | **73.4%** | 26.6% | 32.1% |
| Additional ablation movies | 68 / 87 | 66 | 76.0% | **76.9%** | 23.1% | 67.5% |
| Separate WKS220 group | 44 / 57 | 36 | **80.3%** | 54.6% | 45.4% | 74.0% |
| Embryos, four frames | 20,062 / 32,373 | 5,186 | 51.8% | 57.0% | 44.0% | **61.2%** |
| Embryos, eight frames | 8,801 / 32,373 | 3,105 | 52.3% | 53.6% | 46.7% | **60.6%** |

The primary comparison required the two-reading average to exceed 55% accuracy and beat Current by at least five percentage points, with at least three movies and 20 pairs contributing. Only the original organoids and four-frame embryo test passed. For the original organoids, the starting gap is large enough that averaging always favors the cell that started brighter. Continuing the trend for another four hours favors the other cell. Noise alone can cause an apparent trend that then reverses.

## How much do the matching rules matter?

- **Equal votes.** We average accuracy within each movie first, then weight original movies equally, additional movies by filename group and embryo movies by reporter gene. Empty movies do not receive a score. Giving every pair one vote instead puts the additional ablation average at 58.8% against 64.7% for Current. The comparison reverses.
- **One match per cell.** Choosing disjoint pairs in order of closest current readings leaves four scored pairs in two original movies. In the ten additional movies 21 pairs remain and the two-reading average loses 5.6 percentage points. In embryos the gain at four frames falls from 5.25 to 4.25 percentage points.
- **Opposite trends.** With the extra requirement that one cell rose and one fell, only 13 original pairs have outcomes. The two-reading average scores 66.7% against 51.9% for Current. In the additional movies the scores are 82.7% and 66.2% on 35 pairs. This subset cannot replace the result on all qualifying pairs.
- **Unobserved futures.** If every lost pair could be ordered, the original accuracy difference could fall anywhere from −33.4 to +41.0 percentage points. The corresponding bounds for embryos at four frames are −15.5 to +22.3 points. These worst-case bounds allow any ordering when predictions differ. Dividing cells may no longer have a unique endpoint.

A practical next comparison should preserve identities through the endpoint and include a repeated-measurement control for noise. The data here provide no dependable basis for deciding that two visually similar cells have different future fates.

## Reproduce

Use the [organoid](night-reliability.md#reproduce) and [embryo](night-epic.md) data setup. Then run

```sh
python -m space_temp.night_matched --training data/tracks --data data/perturbations --archive data/EPIC-2011.zip
diff -r results/night/matched runs/night/matched
```

[Code](../src/space_temp/night_matched.py) · [Tests](../tests/test_night_matched.py) · [Match tolerances, counts and bounds](../results/night/matched/summary.csv) · [Individual recordings](../results/night/matched/movies.csv)
