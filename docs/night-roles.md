# Does learning both probe roles improve the map?

**Learning both probe roles did little for the main prediction.** The combined model scored **0.69874**, below the original 0.70607 and the 0.72107 goal. It improved the finer spatial score for all eight protein estimates after averaging donors. Replacing the role-specific examples with copies of the combined target produced nearly the same finer score.

In [the measurement used here](night-margins.md), two probes contribute to every count. First and second refer to the two ends of a pair in the count table. Imagine two tissue spots with 100 counts each. CD20 appears first three times and second once in one spot. The numbers are reversed in the other spot. Our standard target gives both spots the same CD20 score of 4/100. Could learning the two numbers separately help a model estimate their sum from RNA?

## What the model saw

The test data were the same 22 RNA proportions and relative locations in three fixed tonsil sections. The network saw measurements within a spot and averages at three distances. All protein measurements used for training came from the other donor. We first held out D1, then A1 and B1 together.

The network estimated where each spot would rank for each of eight protein markers. It also answered seven questions about those ranks, such as whether a spot was above the 75th percentile. During training, half of the weight went to the combined measurement and a quarter to each probe role. Only predictions for the combined measurement contributed to the main score. The **primary blend** averaged the network's ranks with those from the [original model](search-links.md).

We chose three of four RNA representations and their training durations on held-back training blocks. We averaged across those choices and three initializations. All comparisons kept the same choices, durations and seeds. The [plan](night-roles-plan.md) specifies the full procedure.

## What improved?

| Prediction | Overall | Hold out A+B | Hold out D | Broad | Finer | Within tiles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original ensemble | 0.70607 | 0.69675 | 0.73879 | 0.81293 | 0.53872 | 0.66063 |
| **Primary blend** | 0.69874 | 0.69746 | 0.74919 | 0.81245 | 0.55324 | 0.66965 |
| Blend, copies of combined target | 0.69828 | 0.69764 | 0.74780 | 0.81065 | 0.55306 | 0.66880 |
| Blend, randomized orientation | 0.69815 | 0.69792 | 0.74723 | 0.81106 | 0.55328 | 0.66951 |
| Blend, rank loss alone | 0.70108 | 0.69591 | 0.75223 | 0.81328 | 0.55380 | 0.67112 |
| Network alone | 0.67612 | 0.67094 | 0.74556 | 0.80739 | 0.53777 | 0.65719 |
| Network, copies of combined target | 0.67580 | 0.66847 | 0.74242 | 0.80381 | 0.53658 | 0.65489 |
| Network, randomized orientation | 0.67722 | 0.66858 | 0.74108 | 0.80428 | 0.53724 | 0.65632 |
| Network, rank loss alone | 0.68085 | 0.67478 | 0.75151 | 0.80694 | 0.53826 | 0.65956 |

Each score is a correlation across spots. We average sections within each donor and then average donors for each marker. The overall column reports the median across markers. The two donor medians are separate checks. The [broad and finer scores](night-align.md) separate the smoothest 1/32 of spatial patterns from the remaining details. The [tile check](search-cognate.md) subtracts the mean ranks in small regions.

The [main goal](night-plan.md) required 0.72107 overall and a gain in each donor. The primary blend only met the donor conditions. It gained 0.00071 on A+B and 0.01041 on D. Training on D1 quadrants selected the shortest checkpoint, 100 steps, for all three designs. Training on whole A1 and B1 sections selected 700, 700 and 1,400 steps.

The **finer score** rose from 0.53872 to 0.55324. The gain of 0.01452 exceeded the separate 0.010 requirement, with gains of 0.00597 on A+B and 0.01719 on D. Within tiles, the median rose by 0.00902. The broad score fell by 0.00048.

## Were both probe roles necessary?

- **Copies** gave the network three copies of the combined target. This keeps the number of predicted quantities fixed.
- **Randomized orientation** changed which end came first in training while preserving every spot's unordered pair counts and the total count for each direction in the section. The eight combined targets stayed identical. We grouped all other probes into a ninth category for this check.
- **Rank loss alone** removed the seven threshold questions, keeping the real probe roles.

The primary blend needed to beat each control by at least 0.005 overall with gains on both donors. It gained only 0.00046 over copies and 0.00059 over randomized orientation. Both controls scored slightly higher on A+B. Removing the threshold questions improved the overall score by 0.00234. None of the comparisons supported attributing a gain to the real probe roles or the threshold questions.

The finer scores for real and randomized orientations differed by less than 0.00005. Combining two predictors appears to help recover finer variation. The network by itself scored 0.53777 there, slightly below the original 0.53872.

We added a [check of the training labels](../results/night/roles/role_perturbation.csv) after seeing the scores. The smallest number of reversals needed to produce the randomized counts was 1.45% to 1.64% of all grouped pairs. Was that enough to change the labels? Before and after randomization, the first and second probe ranks still correlated at 0.905 and 0.920 respectively. But their **difference** correlated at only 0.066. These values average seeds and sections within each donor, then donors within each marker before taking the median. The control disrupted much of the variation between roles while retaining their shared signal.

## Can RNA predict the difference between the two probe roles?

We subtracted the predicted percentile for the second role from the predicted percentile for the first role. We compared that difference to the same difference in the measured data. For the adjusted scores we removed linear associations with the ranks of measured combined abundance and total pair count from both differences. The measured values enter this calculation after prediction.

| Donor | Both roles, raw | Randomized, raw | Both roles, adjusted | Randomized, adjusted |
| --- | ---: | ---: | ---: | ---: |
| A+B | 0.07316 | 0.00784 | 0.05694 | 0.01197 |
| D | 0.16301 | 0.04463 | 0.12445 | 0.04614 |
| Both | 0.10682 | -0.00319 | 0.08645 | 0.01904 |

This comparison required an adjusted correlation of at least 0.10 and a gain of at least 0.05 over randomized training on each donor. D met both conditions. A+B reached 0.05694, ahead of randomized training by only 0.04497. The role difference did not transfer consistently.

## Which markers behaved differently?

| Marker | Full original | Full new | Finer original | Finer new | Role difference | Randomized |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CD3 | 0.78635 | 0.80543 | 0.60544 | 0.62864 | 0.06062 | 0.04381 |
| CD4 | 0.71821 | 0.74544 | 0.58102 | 0.61413 | 0.14167 | -0.00044 |
| CD8 | 0.67625 | 0.68067 | 0.40619 | 0.42305 | 0.08121 | 0.02626 |
| CD20 | 0.68761 | 0.69090 | 0.55318 | 0.58170 | 0.19616 | 0.00409 |
| CD21 | 0.80560 | 0.80735 | 0.71582 | 0.73199 | 0.08771 | 0.07493 |
| CD27 | 0.69482 | 0.69415 | 0.46465 | 0.47800 | 0.08518 | -0.02653 |
| CD38 | 0.71733 | 0.70332 | 0.52426 | 0.52477 | 0.07488 | 0.03185 |
| PD1 | 0.67411 | 0.66198 | 0.32349 | 0.34256 | 0.13249 | 0.01181 |

The last two columns show adjusted correlations for predicting the role difference with real or randomized training labels. These use a different target from the other columns.

Five of eight full-map correlations improved. The largest gain was CD4, up 0.02723. The mean across markers rose from 0.72004 to 0.72365. The median fell because the middle two markers after averaging the donors were CD27 and CD38 for both models. Both declined, with CD38 down 0.01400. Taking the median within each donor selects different middle values. This explains why the two donor medians can rise while the overall median falls.

These are two familiar donors from one study. The two ends can differ for reasons such as probe chemistry or cell composition. This experiment cannot show physical protein interactions, identify causes of local variation or predict changes over time.

## Reproduce

The [plan was committed before fitting](https://github.com/kadenpriebe/space-temp/commit/e60d19b7996493e95cea54452ca7216d9abcda52). After [installation and data setup](../README.md#run-the-experiments), run from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m space_temp.night_roles --data data --out runs/night/roles
diff -r results/night/roles runs/night/roles
python -m unittest discover -s tests -p test_night_roles.py
```

In a second run we hid all test protein measurements and probe counts until scoring. All 48 saved training and prediction checkpoints matched. A separate calculation using the saved rank votes reproduced 768 validation scores, all six selected configurations, 216 full-map scores and 48 role comparisons at the reported precision. The 17 original tables were unchanged after adding the training-label check.

[Code](../src/space_temp/night_roles.py) · [Tests](../tests/test_night_roles.py) · [Validation blocks](../results/night/roles/validation.csv) · [Candidate scores](../results/night/roles/grid.csv) · [Selections](../results/night/roles/choices.csv) · [Orientation checks](../results/night/roles/orientation.csv) · [Changes in role labels](../results/night/roles/role_perturbation.csv) · [Prediction fingerprints](../results/night/roles/predictions.csv)

**Combined target** · [Decisions](../results/night/roles/decisions.csv) · [Summary](../results/night/roles/summary.csv) · [Donor medians](../results/night/roles/medians.csv) · [Markers](../results/night/roles/markers.csv) · [Donors by marker](../results/night/roles/donors.csv) · [Sections](../results/night/roles/fields.csv)

**Role difference** · [Decisions](../results/night/roles/role_decisions.csv) · [Summary](../results/night/roles/role_summary.csv) · [Donor medians](../results/night/roles/role_medians.csv) · [Markers](../results/night/roles/role_markers.csv) · [Donors by marker](../results/night/roles/role_donors.csv) · [Sections](../results/night/roles/role_fields.csv)
