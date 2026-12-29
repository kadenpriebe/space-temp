# Paying attention to close rankings barely changed the value of feedback

Suppose two unmeasured spots have almost equal predicted CD20. A reading elsewhere might change both estimates by the same amount, leaving the order intact. We favored readings that could separate them. We tested 2,048 pairs of target spots in each replay and repeated the calculation after every purchase.

**Using the latest protein values to choose each site bought at most 0.00029 additional rank correlation over planning the same strategy in advance.** Neither the [original goal](night-plan.md) nor the [feedback-specific check](night-pairplan-plan.md) passed.

## What changed?

We kept the [previous comparison](night-boundary.md) fixed, including the 15-site budget, 22 RNA channels, eight protein estimates and the prediction algorithm. Instead of grouping spots into ten bins, the new rule estimates the uncertainty in a pair's order. It values a measurement more when it could change the gap in predictions between those two spots.

The working model uses uncertainty under a particular spatial and RNA similarity kernel. The algorithm updates its covariance from the selected locations. It also updates predicted gaps using measured values. Fixed updates only the covariance. Shuffled assigns the observed errors to different sites when computing gaps. All predictions use correctly paired measurements.

## How much did feedback add?

Each entry is Feedback minus the comparison method in mean rank correlation at 15 sites. Positive favors Feedback.

| Comparison | Original scattered | Original region | New scattered | New region |
| --- | ---: | ---: | ---: | ---: |
| RNA coverage with the earlier predictor | +0.01344 | +0.00938 | +0.01339 | +0.01254 |
| RNA coverage with the same predictor | +0.00189 | +0.00774 | +0.00186 | +0.01012 |
| Targeted coverage | +0.00046 | −0.00037 | +0.00009 | +0.00029 |
| Fixed pair plan | +0.00017 | +0.00002 | +0.00025 | +0.00028 |
| Shuffled feedback | +0.00025 | −0.00010 | +0.00014 | +0.00030 |

The first two rows had to reach 0.010 in each of the two original columns, with positive gains in both new ones. The last three needed 0.002 in every column to support a separate benefit of feedback. The apparent gain against the earlier predictor includes changing the reconstruction method.

The 32 original and 128 new masks per test used the same two donors. In new regions, the adaptive and fixed pair plans shared 9.48 of the ten sites beyond the five common starts. In scattered tests they shared 7.96. When choices are so similar, waiting for the results before planning the next site has little room to help with this model.

## Reproduce

Use the [original spatial data](search-links.md). The program checks previous fixed baselines on the original masks. A numerical test independently recomputes uncertainty reduction from the entire covariance matrix, including the two target locations.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m space_temp.night_pairplan --data data --out runs/night/pairplan
diff -r results/night/pairplan runs/night/pairplan
```

[Code](../src/space_temp/night_pairplan.py) · [Tests](../tests/test_night_pairplan.py) · [Decision](../results/night/pairplan/decision.csv) · [Scores](../results/night/pairplan/summary.csv) · [Donors](../results/night/pairplan/donors.csv) · [Contrasts](../results/night/pairplan/paired.csv) · [Shared sites](../results/night/pairplan/shared.csv)
