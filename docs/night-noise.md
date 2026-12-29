# Did the thinning rule give a smaller RNA panel an advantage?

**The smaller panel also won when both panels got exactly the same total at every spot.** In the main Poisson check, 22 supervised genes beat 128 by 0.05243 at the smaller count budget and by 0.03143 at the larger one. Both donors and all eight protein estimates favored 22 genes after averaging over the new draws.

## Results

Each score is a median rank correlation across proteins. A positive gain means the 22-gene model scored higher. The A+B and D columns show differences in each held-out donor’s median. The last column uses the mean across proteins. The nominal budgets are targets in counts per spot. Because some spots had fewer counts available, the Poisson check actually averaged 30.80 and 106.47 counts.

| Simulation | Budget | 22 genes | 128 genes | Median gain | A+B gain | D gain | Mean gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Poisson | 32 | 0.65971 | 0.60728 | +0.05243 | +0.07390 | +0.04115 | +0.04790 |
| Poisson | 128 | 0.68464 | 0.65321 | +0.03143 | +0.04825 | +0.02064 | +0.03001 |
| Binomial | 32 | 0.65973 | 0.61126 | +0.04847 | +0.06754 | +0.04047 | +0.04611 |
| Binomial | 128 | 0.68923 | 0.65848 | +0.03075 | +0.03607 | +0.01677 | +0.02524 |
| Fixed total | 32 | 0.65691 | 0.61040 | +0.04650 | +0.07467 | +0.02932 | +0.04328 |
| Fixed total | 128 | 0.68305 | 0.66209 | +0.02096 | +0.03842 | +0.00605 | +0.02411 |
| Poisson, alternate cap | 32 | 0.65861 | 0.60873 | +0.04988 | +0.06645 | +0.03346 | +0.04476 |
| Poisson, alternate cap | 128 | 0.69161 | 0.66336 | +0.02825 | +0.03727 | +0.01913 | +0.02205 |

The main comparison passed the decision rule below. Across all 12 Poisson draws at each budget, the median difference favored 22 genes. The fixed-total check had more variation at the higher budget, with nine wins out of 12. In the alternate-cap check at that budget, CD20 slightly favored 128 genes. Repeating a simulation on these two donors describes numerical variation only.

## What this rules out

Binomial thinning did generate less total-count noise for 22 genes. At the higher budget, the average squared difference between a spot’s retained count and its expected count was 81.39 for 22 genes and 97.94 for 128. With the paired Poisson model both had 106.28. Both had zero deviation from their shared target under the fixed-total scheme. The smaller-panel advantage survived both changes.

This rules out unequal binomial count variance as a necessary explanation for this result. The broader model may still be disadvantaged by learning from many weak inputs, by the particular genes selected or by the way count noise was simulated. A test on real targeted measurements from new donors would be needed before choosing an assay. This sensitivity check changes the input panel and does not count toward the [original fixed-panel model goal](night-plan.md).

## Decision rule set before the new simulations

The [panel breadth experiment](night-breadth.md) favored 22 supervised genes over 128 at both limited budgets. One possible explanation is the way we simulated measurement noise. Binomial thinning retains a larger fraction of a small panel when it starts with fewer counts. That can add less noise to the smaller panel.

**Primary check.** Use independent Poisson counts within each panel while matching the total number of draws at every spot between the two panels. Keep the same cap and both count budgets. Call the smaller-panel advantage consistent with this check if the 22-gene median exceeds the 128-gene median by at least 0.01 at both budgets, both donor medians favor 22 genes at both budgets and the mean over proteins also favors 22 genes at both budgets. A failure on any condition limits the claim. These simulated draws reuse the same donors and do not constitute independent confirmation.

Keep both donor folds, the training-only supervised gene order, panel-only normalization, the fixed six-penalty model and all eight protein estimates. Fit the model on each simulated training donor before scoring the other donor. Use 12 new pairs of draws per condition. Both widths see the same spots at the same expected count. Score correlations within each image, then average draws and images within donors, then donors within each protein. Report the median across proteins, both donor medians and the protein mean. A positive difference favors 22 genes.

## How the paired checks work

- **Paired binomial.** Repeat the original count-retention model with new draws. Share decisions on the first 22 genes whenever possible. Each panel retains the same expected total per spot. The realized totals can differ.
- **Paired Poisson.** Draw one Poisson total per spot. Allocate it across the 128 genes in proportion to the observed counts. Keep the draws assigned to the first 22 genes and reassign draws falling outside that list among the 22 in proportion to their observed counts. Each panel has the same realized total at every spot. Within each panel, each gene has an independent Poisson marginal conditional on the original profile and target expectation.
- **Fixed total.** Use the same allocation but set the total to the exact target. This removes variation in the total while keeping sampling noise in individual genes.
- **Alternate cap.** Repeat the Poisson model using availability in the 22 supervised genes to cap both panels. The other checks use availability in the first eight genes of both lists as in the earlier study.

Every resampling model starts from a measured count matrix. Poisson and fixed-total sampling with replacement may produce more counts for a particular gene than the original observation. None can recover an unobserved gene at a spot. These checks describe model sensitivity to assumptions about count noise. They cannot predict the performance or cost of an instrument.

## Reproduce

After [installation](../README.md#run-the-experiments), run the following commands.

```sh
space-temp-fetch --data data
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_noise --data data --out runs/night/noise
```

[Code](../src/space_temp/night_noise.py) · [Overall scores](../results/night/noise/summary.csv) · [Donors](../results/night/noise/donors.csv) · [Targets](../results/night/noise/targets.csv) · [All draws](../results/night/noise/draws.csv) · [Count variance checks](../results/night/noise/noise.csv)
