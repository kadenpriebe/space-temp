# Which protein maps should we trust at each spatial scale?

**Learning how to combine five predictions improved fine detail for all eight protein estimates after averaging the two donors.** Learning separate weights for broad and fine patterns made little additional difference. The combined model scored **0.70975**, up from **0.70607** on the [original benchmark](search-links.md). It fell short of the 0.72107 goal.

Imagine that several models agree that a marker is abundant in one region, but disagree on which spot inside that region ranks highest. We asked whether mistakes on held-back pieces of a training image tell us which models to trust on a new image. We used the same 22 RNA measurements and locations from three human tonsil sections, with the same eight [protein abundance estimates](night-margins.md) for scoring.

## How we kept test proteins out of training

To predict section D1, we used only the other donor's A1 and B1 sections for training.

1. Fit each of five predictors on A1 and predict B1. Reverse the roles to predict A1. Select each predictor's settings inside its training section. Each predictor now has two practice maps. Each was made without using the answers for its own section.
2. [Separate each map](night-align.md) into the smoothest 1/32 of spatial patterns and the finer details. Using the practice maps and answers, estimate how much weight to give each predictor in each part. Large errors make a model less useful unless it corrects another model's mistakes.
3. Refit each predictor using both training sections and predict D1. Combine the five broad patterns using the learned broad weights, combine their finer details using the finer weights, then sum the two maps.

To predict A1 and B1, repeat the procedure using the four quadrants of D1 for practice. A quadrant is a smaller part of one section. The two training setups can give different lessons about how well each predictor transfers.

The [locked plan](https://github.com/kadenpriebe/space-temp/commit/6fe48c6bec9163f0a9c9d880b18a459a9008c18a) specifies nonnegative regressions with a penalty toward the original model. Each marker gets the average of its own fitted weights and weights shared across all eight markers. We average over three penalty strengths. The table shows the final weights averaged across markers. They can sum to less than one because each part's scale can change.

| Training maps and component | Original | Gene pairs | Local | Adaptive | Regional |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 and B1, broad | 0.447 | 0.174 | 0.102 | 0.032 | 0.002 |
| A1 and B1, finer | 0.517 | 0.009 | 0.010 | 0.150 | 0.109 |
| D1 quadrants, broad | 0.433 | 0.074 | 0.012 | 0.054 | 0.166 |
| D1 quadrants, finer | 0.403 | 0.005 | 0.030 | 0.128 | 0.153 |

The [gene-pair predictor](night-balance.md) received more weight on broad patterns in both training donors. The [similarity-weighted predictor](night-rna.md) received more weight on finer patterns. The regional predictor uses the [multi-band regression](night-align.md) without covariance adjustment. The local predictor uses each spot's RNA without neighbor features.

## What improved?

| Method | Overall | Hold out A+B | Hold out D | Broad | Finer | Within tiles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Learn broad and finer weights** | 0.70975 | 0.70938 | 0.73971 | 0.81785 | 0.54728 | 0.66759 |
| Original ensemble | 0.70607 | 0.69675 | 0.73879 | 0.81293 | 0.53872 | 0.66063 |
| Gene pairs | 0.70764 | 0.71155 | 0.73106 | 0.80634 | 0.52711 | 0.65625 |
| Regional | 0.69879 | 0.71426 | 0.72565 | 0.80400 | 0.53608 | 0.65759 |
| Local RNA | 0.63138 | 0.61280 | 0.63443 | 0.77047 | 0.42911 | 0.57346 |
| Similarity-weighted neighbors | 0.70387 | 0.69811 | 0.73623 | 0.80883 | 0.53635 | 0.65802 |
| Equal ranks | 0.70452 | 0.71624 | 0.73324 | 0.80886 | 0.53828 | 0.66434 |
| Learn one set of weights | 0.70958 | 0.70838 | 0.73910 | 0.81669 | 0.54567 | 0.66608 |
| Learn weights on random groups | 0.70949 | 0.70873 | 0.73871 | 0.81649 | 0.54553 | 0.66577 |
| Broadest 1/16 | 0.70952 | 0.70853 | 0.73916 | 0.81715 | 0.54651 | 0.66752 |
| Broadest 1/64 | 0.70939 | 0.70776 | 0.74038 | 0.81803 | 0.54633 | 0.66724 |
| Keep original broad patterns | 0.70299 | 0.69286 | 0.73666 | 0.81056 | 0.54588 | 0.65658 |
| Keep original finer details | 0.70419 | 0.69983 | 0.73585 | 0.82064 | 0.53744 | 0.65811 |
| Separate weights by marker | 0.71038 | 0.70931 | 0.73991 | 0.81837 | 0.54548 | 0.66637 |
| Same weights for all markers | 0.71004 | 0.70907 | 0.73923 | 0.81715 | 0.54839 | 0.66793 |

Scores are median correlations across the eight protein estimates. We rank spots in each section, average section scores within donor, then average donors within each marker. The overall score can differ from the average of the two donor medians. The [mean](../results/night/stack/summary.csv) across markers rose from 0.72004 to 0.72477.

All broad and finer columns use the same 1/32 split for scoring, even when a different partition was used to fit. The random comparison averages three seeds. The final column removes average ranks in [small square tiles](search-cognate.md). It checks a second definition of local variation.

| Decision fixed before fitting | Observed gain | Required gain | Outcome |
| --- | ---: | ---: | --- |
| Overall vs original | +0.00368 | +0.01500 | Missed |
| Overall vs one set of weights | +0.00018 | +0.00500 | Missed |
| Overall vs random grouping | +0.00026 | +0.00500 | Missed |
| Finer details vs original | +0.00856 | +0.01000 | Missed |

Each comparison also required an improvement in both donor medians. All four met that condition. Against the original model, the full score improved by 0.01263 in A+B and only 0.00093 in D. The finer score improved by 0.01028 and 0.00537 respectively. The broad score rose by 0.00492, passing the safeguard against losing more than 0.005 there.

## How consistent were those changes?

| Marker | Full original | Full new | Broad original | Broad new | Finer original | Finer new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CD3 | 0.78635 | 0.79740 | 0.85847 | 0.86827 | 0.60544 | 0.61869 |
| CD4 | 0.71821 | 0.72651 | 0.77274 | 0.77929 | 0.58102 | 0.59589 |
| CD8 | 0.67625 | 0.68196 | 0.82542 | 0.82900 | 0.40619 | 0.41481 |
| CD20 | 0.68761 | 0.69634 | 0.73815 | 0.74581 | 0.55318 | 0.56829 |
| CD21 | 0.80560 | 0.80516 | 0.83768 | 0.83544 | 0.71582 | 0.72545 |
| CD27 | 0.69482 | 0.69693 | 0.84676 | 0.84898 | 0.46465 | 0.46955 |
| CD38 | 0.71733 | 0.72258 | 0.80045 | 0.80670 | 0.52426 | 0.52626 |
| PD1 | 0.67411 | 0.67132 | 0.78723 | 0.78217 | 0.32349 | 0.33236 |

In [individual donors](../results/night/stack/donors.csv), the finer score improved in 15 of 16 marker comparisons. CD38 in D declined by 0.0013. Within tiles, all 16 improved. The full score improved in 11 of 16. These comparisons share the same donors and cannot be counted as independent experiments.

For PD1 the finer score went up even as the broad score and the full score fell. This is why it helps to measure both kinds of spatial agreement. A single score can conceal that tradeoff.

The small gains over the one-scale and random controls give little evidence for a special benefit of separating the weights by spatial scale. These two donors have informed earlier model choices. Further work needs new donors to test transfer. There are no repeated measurements over time in this experiment.

## Reproduce

A second run hid the test donor's protein values until scoring and reproduced every table byte for byte. As a separate check, we took the five predictors' saved ranks and refit the combinations in graph coordinates by testing all 32 possible subsets of nonzero coefficients. All 1,680 weights, 240 training and 408 test marker comparisons matched at the reported precision. The program below replays the primary calculation from the original archive.

After [installation and data setup](../README.md#run-the-experiments), run from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m space_temp.night_stack --data data --out runs/night/stack
diff -r results/night/stack runs/night/stack
python -m unittest discover -s tests -p test_night_stack.py
```

[Plan](night-stack-plan.md) · [Code](../src/space_temp/night_stack.py) · [Tests](../tests/test_night_stack.py) · [Training predictions](../results/night/stack/validation.csv) · [Training scores by scale](../results/night/stack/validation_scores.csv) · [Weights](../results/night/stack/weights.csv)

[Prediction fingerprints](../results/night/stack/predictions.csv) · [Decisions](../results/night/stack/decisions.csv) · [Scorecard](../results/night/stack/summary.csv) · [Donor medians](../results/night/stack/medians.csv) · [Donor and marker scores](../results/night/stack/donors.csv) · [Marker scores](../results/night/stack/targets.csv) · [Section scores](../results/night/stack/fields.csv)

[Contributions to the mean correlation](../results/night/stack/terms.csv) · [Contributions by marker](../results/night/stack/marker_terms.csv)
