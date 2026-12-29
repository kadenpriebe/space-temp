# Where does the agreement between RNA and protein maps come from?

**Broad patterns account for 82.0% of the earlier model's mean rank correlation.** A model can score well by finding a region of the tissue where an estimated protein is abundant. A harder test is to remove that regional pattern and ask whether the model still resolves differences from spot to spot.

On the [same tonsil sections](search-links.md), the earlier ensemble scored **0.70607** by the original median correlation metric. Removing the broad patterns from both maps reduced the median to **0.53872**. Removing the same number of random patterns left it at **0.70712**. There is still agreement at finer scales, and its strength depends on the protein.

## How to read the 82% result

For each protein we rank spots from low to high in both the predicted and the measured map. We then split each rank map into two parts.

- **Broad patterns** vary slowly between neighboring spots. Connect each spot to its 12 nearest neighbors. The graph Laplacian gives a set of spatial patterns ordered by how rapidly they vary across these connections. Keep the smoothest 1/32 of the nonconstant patterns. This amounts to 100 patterns in each of A1 and B1 and 83 in D1.
- **Finer details** are what remains after subtracting that smooth map. These can include local biology, measurement noise and substantial remaining spatial structure.

The two parts are orthogonal, so each full rank correlation splits exactly into two contributions. We calculate both using the **same full-map denominator**. Across the eight markers, the mean correlation of 0.72004 consists of 0.59031 from broad patterns plus 0.12972 from finer details, allowing for rounding. Dividing 0.59031 by 0.72004 gives **82.0%**. This fraction describes the model's rank agreement under this particular spatial split. It does not estimate the fraction of molecules recovered, prediction accuracy, variance explained or the value of an extra measurement.

| Protein estimate | Full correlation | Broad term | Finer term | Broad share | Correlation of finer details alone |
| --- | ---: | ---: | ---: | ---: | ---: |
| CD3 | 0.78635 | 0.63650 | 0.14985 | 80.9% | 0.60544 |
| CD4 | 0.71821 | 0.56497 | 0.15324 | 78.7% | 0.58102 |
| CD8 | 0.67625 | 0.55657 | 0.11967 | 82.3% | 0.40619 |
| CD20 | 0.68761 | 0.56056 | 0.12705 | 81.5% | 0.55318 |
| CD21 | 0.80560 | 0.64756 | 0.15804 | 80.4% | 0.71582 |
| CD27 | 0.69482 | 0.54515 | 0.14967 | 78.5% | 0.46465 |
| CD38 | 0.71733 | 0.59054 | 0.12679 | 82.3% | 0.52426 |
| PD1 | 0.67411 | 0.62063 | 0.05347 | 92.1% | 0.32349 |
| **Mean** | **0.72004** | **0.59031** | **0.12972** | **82.0%** | |

The **last column** rescales each residual map by its own remaining variation before comparing the maps. That is why it can be much larger than the finer term. For example, PD1 scored 0.67411 overall and only 0.32349 on the finer details alone. CD21 retained 0.71582. The median of the last column is 0.53872.

We equally weight sections within each donor, then donors within each marker. The additive calculation uses the **mean** across markers because medians need not add. The original benchmark still uses the **median**. The [plan](night-align-plan.md) fixed the 1/32 cutoff and removal control. We added the exact additive breakdown to make the result easier to interpret. The [marker terms](../results/night/align/marker_terms.csv) and [summary terms](../results/night/align/terms.csv) show the numbers behind the calculation to eight decimal places.

## Does training at different scales improve the model?

**The primary model missed all three performance requirements.** Its median was 0.68766, below the 0.72107 goal. It also trailed the earlier ensemble on each donor. It split the RNA and training protein maps into groups of spatial patterns, fitted a separate regression for each group, and adjusted how strongly the RNA features varied together within each group. Each model received the same 22 RNA proportions and relative positions. Only the training donor contributed protein labels.

| Model | Overall median | Hold out A+B | Hold out D | Broad alone | Finer alone | Within tiles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier ensemble | 0.70607 | 0.69675 | 0.73879 | 0.81293 | 0.53872 | 0.66063 |
| Earlier shared gene-pair model | 0.70764 | 0.71155 | 0.73106 | 0.80634 | 0.52711 | 0.65625 |
| **New model with scale and covariance adjustment** | 0.68766 | 0.67296 | 0.72475 | 0.78157 | 0.52885 | 0.64516 |
| Same settings, remove adjustment | 0.69007 | 0.70991 | 0.72921 | 0.80237 | 0.53106 | 0.65194 |
| Tune separately without adjustment | 0.69879 | 0.71426 | 0.72565 | 0.80400 | 0.53608 | 0.65759 |
| Change directions of adjustment | 0.68854 | 0.70789 | 0.73029 | 0.80137 | 0.53100 | 0.65168 |
| Single scale | 0.61757 | 0.62342 | 0.61867 | 0.77144 | 0.40591 | 0.55213 |
| Group patterns at random | 0.60438 | 0.60247 | 0.61948 | 0.75150 | 0.39512 | 0.53996 |
| Equal blend of earlier ensemble and new model | 0.70278 | 0.70054 | 0.73433 | 0.80389 | 0.54273 | 0.66034 |

The two scale columns use the fixed 1/32 split for **evaluation** on every model. The model's own training partitions may differ. The [tile score](search-cognate.md) removes average ranks within small square regions. It tests another definition of local variation.

The new model beat the single-scale version by 0.07009 and the random grouping by 0.08328 overall, with gains on both donors. Separating spatial scales helped within this model family. Adjusting RNA covariance failed all three comparison tests. Retuning without that adjustment improved the median to 0.69879. The earlier ensemble already uses information at several neighborhood sizes.

The [locked plan](https://github.com/kadenpriebe/space-temp/commit/1109b7b17c590c1a8e02852cca45875484e6b9ff) covers candidate partitions, regularization, controls and selection. Each donor's model was chosen on the other donor alone, using two whole sections in A+B or four quadrants in D. We compared 360 combinations per direction and averaged five distinct configurations per selected family. The randomized controls average the scores of three fixed seeds. No control replaces the primary result.

The single-scale control cancels out the spatial transform. An audit found that floating-point noise in the transform broke ties between identical RNA profiles. We restored those ties in validation and prediction. This changed the single-scale median by less than 0.00001 and left the primary result unchanged.

## What might those regional patterns represent?

On average, the smoothest 1/32 of the patterns accounted for **65.5% of measured rank variance** across markers. Three same-size random subsets averaged 2.3%. The 65.5% figure describes the measured map alone. The 82.0% figure above involves both predictions and measurements.

A simple contrast between RNA markers associated with B and T cells correlated with the broad measured CD3 pattern at −0.725 and CD21 at +0.471. Its correlation with the broad CD20 pattern was only −0.038. Correlations with weighted local spot density ranged from −0.068 to +0.167 after averaging sections and donors within each protein. These indicators leave cell composition, capture efficiency and other shared variation unresolved.

The [targets](night-margins.md) are relative probe-count estimates. Two familiar donors and three fixed sections provide a limited test of transfer. These results cannot establish molecular binding, single-cell precision or a need for repeated measurements over time. For Space-Temp, report separate regional and finer-scale scores whenever a model claims spatial resolution.

## Reproduce

After [installation and data setup](../README.md#run-the-experiments), run from the repository root. The code verifies the Sprox-seq archive and both earlier comparison scores. The temporary directory holds about 220 MiB of spatial bases during fitting.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m space_temp.night_align --data data --out runs/night/align
diff -r results/night/align runs/night/align
python -m unittest discover -s tests -p test_night_align.py
```

[Code](../src/space_temp/night_align.py) · [Tests](../tests/test_night_align.py) · [Source selections](../results/night/align/choices.csv) · [Full validation grid](../results/night/align/grid.csv) · [Prediction fingerprints](../results/night/align/predictions.csv) · [Decisions](../results/night/align/decisions.csv)

[Scorecard](../results/night/align/summary.csv) · [Donor medians](../results/night/align/medians.csv) · [Per donor and protein](../results/night/align/donors.csv) · [Per protein](../results/night/align/targets.csv) · [Section scores](../results/night/align/fields.csv)

[Measured variation](../results/night/align/components.csv) · [RNA and density comparisons](../results/night/align/indicators.csv) · [Protein contributions](../results/night/align/marker_terms.csv) · [Average contributions](../results/night/align/terms.csv)
