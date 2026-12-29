# Do two halves of the protein counts agree where the RNA model falls short?

**Yes, on the same three tonsil sections.** We divided the recorded protein probe pairs at each spot into two disjoint sets. We removed broad patterns and the part that tracked the RNA prediction and assay depths. The remaining maps had a median correlation of **0.3784** when compared at the same spot. Moving one map to nearby spots with similar counts reduced that to **0.0346**.

For Space-Temp, this gives a reason to test whether a direct protein measurement adds useful local information. Some detail that the [original RNA predictor](search-links.md) missed is visible in both halves of the counts. The data here come from a single assay on each fixed section. They cannot show whether that detail persists across independent measurements or changes over time.

## How to read the test

Imagine a spot where a marker ranks higher than expected from its surroundings, the RNA map and the numbers of molecules counted. Does the second set of protein counts show the same surprise?

1. Predict eight [relative protein abundance estimates](night-margins.md) from 22 RNA proportions and the spatial layout. Train on the other donor. Check that the predictions have exactly the same ranks as the [published maps](../results/night/align/predictions.csv).
2. Give every recorded probe pair a 50% chance of going to each half, keeping the two ends together. A marker's estimate is its number of appearances divided by all pairs in that half at the spot. A pair with the same marker at both ends counts twice. Rank the spots separately in each half and section.
3. Remove the [smoothest 1/32 of spatial patterns](night-align.md) from each rank map. Account for how many protein pairs and RNA counts each spot had before splitting. These totals measure assay depth. Use linear regression to remove the contribution of both depth ranks and the original prediction rank, also restricted to finer scales.
4. Correlate what remains in one half with what remains in the other. The result is a **partial correlation**. It describes agreement after adjustment using the measured outcomes. It is neither a new prediction score nor a percentage of the protein signal recovered.

## What changed when we moved the comparison?

| Donor | Same spot | Nearby | Constant composition | Opposite ends |
| --- | ---: | ---: | ---: | ---: |
| A+B | 0.3572 | 0.0342 | 0.0017 | 0.2310 |
| D | 0.3741 | 0.0253 | 0.0011 | 0.2194 |
| Both | 0.3784 | 0.0346 | 0.0019 | 0.2359 |

- **Nearby** moves the second residual map within small square regions. We matched locations by protein pair counts within each region. The median relative change in those counts ranged from 1.5% to 1.8% across sections. Only two of 9,087 locations had no alternative spot and stayed in place.
- **Constant composition** simulates pairs from a shared distribution for the whole section. It keeps the exact number of pairs in each half at each spot. The near-zero results suggest that different count totals alone would be unlikely to reproduce the measured pattern under this simulation.
- **Opposite ends** scores first probes in one half against second probes in the other, then reverses the comparison. This changes which probe role contributes while keeping the two sets of pairs disjoint.

Both donors passed all [planned checks](night-split-plan.md). Each donor needed a same-spot median of at least 0.10, an advantage of at least 0.05 over nearby spots, an absolute constant-composition median below 0.05 and an opposite-end median of at least 0.05. The same-spot advantage was 0.3231 for A+B and 0.3488 for D. These thresholds describe this diagnostic only.

The table averages 24 splits and sections within each donor, then averages donors for each marker before taking the median across markers. The combined median can exceed both donor medians. Across individual splits the combined same-spot value ranged from 0.3659 to 0.3892. This range measures sensitivity to reassignment of counts. The only donors are A+B and D.

## Which markers carried this pattern?

| Marker | Same spot | Nearby | Constant composition | Opposite ends |
| --- | ---: | ---: | ---: | ---: |
| CD3 | 0.3627 | 0.0293 | 0.0028 | 0.2527 |
| CD4 | 0.4008 | 0.0413 | -0.0004 | 0.2192 |
| CD8 | 0.1804 | 0.0198 | 0.0041 | 0.0975 |
| CD20 | 0.4606 | 0.0357 | -0.0026 | 0.2860 |
| CD21 | 0.6779 | 0.0727 | 0.0005 | 0.4550 |
| CD27 | 0.1508 | 0.0126 | 0.0020 | 0.0601 |
| CD38 | 0.3941 | 0.0663 | 0.0067 | 0.2528 |
| PD1 | 0.2759 | 0.0335 | 0.0019 | 0.1443 |

CD21 had the strongest agreement in the remaining finer details, followed by CD20. CD27 had the weakest. Strong agreement here can coexist with strong RNA prediction. For example, CD21 had a [finer-scale RNA prediction score of 0.7158](night-align.md). The leftover variation in the two halves still correlated at 0.6779. These correlations use different maps and denominators.

## Does the adjustment explain the result?

| Scale | No adjustment | Prediction only | Both depths | Prediction and depths | Also remove all 22 RNAs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full map | 0.8182 | 0.6142 | 0.7895 | 0.6039 | 0.5574 |
| Broad patterns | 0.9900 | 0.9649 | 0.9866 | 0.9625 | 0.9368 |
| Finer details | 0.5419 | 0.3837 | 0.5233 | 0.3784 | 0.3676 |
| Within tiles | 0.7000 | 0.4832 | 0.6666 | 0.4728 | 0.4513 |

Each cell compares the two halves at the same spots. The **finer details** row gives the main result. Its unadjusted correlation was 0.5419 and the correlation after removing the prediction and both depths was 0.3784. Adding the ranks of the 22 individual RNA inputs to the adjustment left 0.3676. A second way to remove local averages, subtracting means in [small square regions](search-cognate.md), also left positive agreement.

A high correlation for broad patterns means those patterns are consistent across the two sets of counts, even after adjustment. It says nothing about the amount of variation left. Correlations rescale both residual maps by their own remaining variation.

## What could still explain it?

Conditioning on the recorded counts couples the halves. Every count assigned to one is unavailable to the other. The two halves also share the tissue preparation, capture conditions and probe chemistry. Technical effects, local cell mixtures and nonlinear relationships with RNA can survive the adjustment. A better RNA model could recover some of this detail. To establish what direct measurements add, one would need an independent readout at corresponding locations.

## Reproduce

The [plan](https://github.com/kadenpriebe/space-temp/commit/38a79a1a6dc5a572ef8b02d8d57d0555d543b74b) was fixed before splitting the protein counts. The [earlier noise test](night-noise.md) varied the RNA available to the model. Here the predictions remain fixed.

A second run reproduced all eight tables byte for byte. A separate calculation rebuilt the pair counts, used an alternate graph eigensolver and fit the adjustments directly by least squares. It agreed with all 2,304 primary values at the reported precision across 24 splits, three sections, eight markers and four comparisons.

After [installation and data setup](../README.md#run-the-experiments), run from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m space_temp.night_split --data data --out runs/night/split
diff -r results/night/split runs/night/split
python -m unittest discover -s tests -p test_night_split.py
```

[Code](../src/space_temp/night_split.py) · [Tests](../tests/test_night_split.py) · [Checks](../results/night/split/decisions.csv) · [Scores by scale and adjustment](../results/night/split/summary.csv) · [Section sizes and swaps](../results/night/split/sections.csv)

[Donor medians](../results/night/split/medians.csv) · [Markers](../results/night/split/markers.csv) · [Donors by marker](../results/night/split/donors.csv) · [Sections by marker](../results/night/split/fields.csv) · [Every split of the primary comparison](../results/night/split/draws.csv)
