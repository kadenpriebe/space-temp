# With limited RNA counts, should we measure more genes?

**The answer changed when we held the number of RNA counts roughly constant.** When we used every available count, a supervised panel with 128 genes scored 0.71005 versus 0.70013 with 22 genes. It also supplied about 1,471 counts per spot instead of 539. At both limited count budgets, the 22-gene panel scored higher on **both donors and all eight protein estimates**.

## What changed as the panel grew?

The numbers below measure how well the model ranked the hidden protein signals. Higher is better. Supervised panels use training protein measurements to choose RNA genes. Spatial panels use the training RNA map alone. For each option, the two limited budgets target 32 or 128 retained RNA counts per spot. The last column for each option keeps all counts.

| RNA genes | Supervised 32 | Supervised 128 | Supervised all | Spatial 32 | Spatial 128 | Spatial all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0.63539 | 0.65618 | 0.66597 | 0.55414 | 0.58730 | 0.60719 |
| 16 | 0.64282 | 0.67181 | 0.67608 | 0.55088 | 0.59008 | 0.61337 |
| 22 | 0.66279 | 0.68635 | 0.70013 | 0.58122 | 0.62180 | 0.65499 |
| 32 | 0.65135 | 0.68658 | 0.70719 | 0.55766 | 0.61534 | 0.66709 |
| 64 | 0.64398 | 0.68346 | 0.71525 | 0.57393 | 0.62492 | 0.67645 |
| 128 | 0.62154 | 0.66527 | 0.71005 | 0.55303 | 0.62108 | 0.69686 |

The average number of retained counts ranged from 30.78 to 30.83 at the smaller budget and from 106.38 to 106.46 at the larger one. Some spots had few measurements to begin with. The simulation caps the available counts at those spots. We trained models at each simulated depth.

### Primary test of widening from 22 to 128 supervised genes

A negative number favors 22 genes. The wider panel missed the target at both limited budgets. The number of retained counts matched within 0.1 count per spot on average within each donor. The 128-gene median fell below the 22-gene median in all 12 draws at each limited budget. The draws reuse the same tissue.

| Count budget | Median change | Change in A+B | Change in D | Mean change | Smallest marker change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 | -0.04124 | -0.05453 | -0.02575 | -0.04247 | CD8 -0.05791 |
| 128 | -0.02108 | -0.03746 | -0.00550 | -0.02386 | PD1 -0.03970 |
| All | +0.00992 | -0.00005 | +0.02552 | +0.00772 | PD1 -0.02786 |

The evidence favors **testing a focused panel alongside a broad one** when counts are limited. It cannot establish an optimal panel size. We picked the gene order using all training counts. A different selection rule or model adapted specifically for sparse readings could change the comparison. These 128 genes extend a supervised list. The [earlier 128-gene experiment](night-rna.md) used a different list, normalization and model.

### Does splitting the counts help?

Using 22 supervised genes, we split the same counts into two parts. Pooling the counts before prediction beat averaging the two predictions in both donor folds. This comparison kept a model trained on all available counts fixed. Training on a similarly thinned reference map instead raised the pooled score from 0.65990 to 0.68635.

| Processing rule | Counts per spot | Median | A+B | D |
| --- | ---: | ---: | ---: | ---: |
| One half | 53.22 | 0.62723 | 0.61739 | 0.67561 |
| Average two predictions | 106.46 | 0.64910 | 0.65093 | 0.68691 |
| Combine counts first | 106.46 | 0.65990 | 0.65358 | 0.70164 |

The split comparison concerns how to combine technical observations of an unchanged sample. It cannot tell us when to return to living tissue.

## Decision rule set before scoring the new widths

Use the two [training-only gene selection rules](night-panel.md), one supervised with protein measurements and one using spatial RNA patterns alone. Extend each ranked list to 128 genes. Use the first 8, 16, 22, 32, 64 or 128 in turn. A model sees counts only for its selected genes and divides each count by the total across those genes. Candidate selection on historical tissue still uses the full training RNA data.

**Main comparison.** Compare 128 versus 22 supervised genes at two expected counts per spot, 32 and 128. Call extra breadth promising at fixed depth only if both budgets meet all of these requirements.

- Median correlation across protein estimates rises by at least 0.015.
- Both donor medians improve.
- No individual protein's donor-balanced correlation falls by more than 0.02.
- Mean retained counts for the two widths agree within 2% of the nominal count budget in each donor.

These are development thresholds for judging this simulation. They have no established economic or biological interpretation. A redesign of the RNA panel cannot satisfy the [original fixed 22-gene objective](night-plan.md). The earliest 22-gene results informed this follow-up. No donor is an independent replication.

## Simulating a limited count budget

Use all 9,087 spots in the original three sections from two donors. Learn the two lists from the opposite donor in each fold. For each spot, cap the target at the smaller of the counts available in the first eight genes of either list. Use that same lower target for **every** width and both methods. This cap protects low-count spots from impossible simulated gains. It also discards some real measurements in wider panels.

For example, to keep 32 counts on average from a panel with 160 measured counts, retain each observed count with probability 0.2. The actual number kept varies. Refit and test the same multiscale model on separately thinned maps. Compare with using all observed counts. Use 12 fixed draws per budget. Average correlations over draws and images within each donor, then donors within each protein, then take the median over proteins. Give each donor the same weight. Keep the average and weakest protein visible too.

**Split-read sensitivity.** At the 128-count budget, randomly assign every retained count to one of two halves. Keep a single regression ensemble trained on all available selected-gene counts from the training donor. Compare its prediction from one half, the average of its two predictions and its prediction after pooling the same counts. Treat an advantage from averaging as worth further testing only if it exceeds 0.005 in both donor medians at 22 supervised genes. Repeating an identical count table gives no extra observations. These halves are simulated partitions of one measurement, with no tissue change or real repeat imaging.

The unit is a count already present in the RNA matrix. Binomial thinning simulates fewer observed counts. It cannot add molecules, resolve repeated detections of a single molecule, model assay chemistry or estimate instrument time or cost.

The cap depends on RNA from both lists. It is part of the simulation and can indirectly affect how sparse each panel looks. The predictors receive no separate cap feature. A narrower panel may retain a larger fraction of its original counts and therefore incur less additional thinning noise. A real low-count assay could distribute observations differently.

## Reproduce

After [installation](../README.md#run-the-experiments), run the following commands. Each draw has separate random streams for the selection method, section, training donor, panel width and budget.

```sh
space-temp-fetch --data data
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_breadth --data data --out runs/night/breadth
```

[Code](../src/space_temp/night_breadth.py) · [All comparisons](../results/night/breadth/summary.csv) · [Donors](../results/night/breadth/donors.csv) · [Targets](../results/night/breadth/targets.csv) · [Each draw](../results/night/breadth/draws.csv) · [Gene order in each fold](../results/night/breadth/order.csv)
