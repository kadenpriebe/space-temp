# How far can 15 protein readings take a model trained by another lab?

A previous lab measured RNA and proteins in tonsils. Our lab has an RNA map of a new section, collected with a different assay. Can we adapt the first lab’s model by measuring proteins at a few sites here? We test three questions separately.

1. How much do paired measurements improve a forecast from another lab?
2. At the same number of measured sites, does the other lab’s model still help?
3. Does choosing the sites from the RNA map beat picking them at random?

## What happened on tonsils?

**Fifteen sites helped, but missed the planned threshold in a hidden region.** The full update improved mean rank correlation by 0.03274 on scattered test spots and 0.01858 in a hidden region. The threshold was 0.020 in each test. Both tonsil sections improved in each test. The gain was positive on 128 of 128 scattered masks and 104 of 128 regional masks after averaging the two sections.

| Protein sites per section | Scattered, sites alone | Scattered, full update | Region, sites alone | Region, full update |
| ---: | ---: | ---: | ---: | ---: |
| 0 | No fit | 0.42201 | No fit | 0.40756 |
| 5 | 0.29708 | 0.42707 | 0.26374 | 0.40773 |
| 15 | 0.45275 | 0.45475 | 0.41139 | 0.42614 |
| 30 | 0.50002 | 0.47789 | 0.45567 | 0.44309 |
| 60 | 0.53045 | 0.50193 | 0.47674 | 0.45608 |
| 120 | 0.55664 | 0.52856 | 0.49810 | 0.47415 |

All rows use the same coverage plan and RNA map. The zero-site row gives the frozen reference. At 15 sites, the full update recovered **31%** of its 120-site gain on scattered spots and **28%** in a hidden region. Those percentages compare gains above zero sites for a single method. At 30, 60 and 120 sites, fitting on measured sites alone scored higher in both tests. These results suggest testing whether to reduce reliance on a reference as measurements accumulate.

### Is the reference still helping at 15 sites?

The full update beat fitting on the same 15 measured sites alone by 0.00200 on scattered spots and 0.01475 inside a region. It won on only 64 of 128 scattered masks and 86 of 128 regional masks. The average advantage met the directional rule in both tests, with considerable variation across masks.

| With the same external reference and 15 sites | Scattered | Hidden region |
| --- | ---: | ---: |
| Random, full update | 0.44387 | 0.41819 |
| Representative, full update | 0.45459 | 0.42718 |
| Coverage, full update | 0.45475 | 0.42614 |
| Coverage, quarter update | 0.43347 | 0.41721 |
| Coverage, shuffled full update | 0.27093 | 0.25592 |

Coverage beat random placement on average in both tests. A simple representative batch came within 0.0011 of coverage in both. Assigning protein panels to the wrong measured spots damaged the predictions, so the useful size of the improvement is best judged against buying no readings.

### Which proteins benefited?

Each number below is the change in correlation after 15 coverage sites with the full update versus the reference alone. We average sections equally. The correction helped five of seven targets but hurt CD3 and CD8, which were strongest under the original reference.

| Protein | Scattered gain | Hidden-region gain |
| --- | ---: | ---: |
| CD3 | −0.00742 | −0.01132 |
| CD4 | +0.02493 | +0.02306 |
| CD8 | −0.01327 | −0.02225 |
| CD20 | +0.07329 | +0.04600 |
| CD21 | +0.04804 | +0.01516 |
| CD27 | +0.08205 | +0.06989 |
| PD1 | +0.02156 | +0.00953 |

### Does the result extend to lymph node sections?

At 15 sites, the full correction changed the scattered score from 0.26363 to 0.27061 and the hidden-region score from 0.22270 to 0.22087. Even at 120 sites, its regional result of 0.22107 remained below the reference alone. The 120-site gain there was negative, so the fraction recovered is left blank. The quarter update at 15 sites scored 0.26882 and 0.22557. These two sequential sections have limited value for assessing transfer across donors.

## Decision rule fixed before the replay

The primary method uses **15 sites per section** and the **full correction** to the [fixed cross-assay model](night-paired.md). We chose a full update because the reference came from a different assay. Five initial sites are random and coverage selects ten more. Require at least **+0.020** in mean Spearman correlation over the zero-site reference for both types of hidden test set on tonsils. Require a positive gain separately on each tonsil section under both tests. This is a research threshold for measuring a new assay. It is distinct from the [feedback goal](night-plan.md).

Report two secondary contrasts at 15 sites for each test. Compare the primary method to fitting just the same 15 measurements, then compare it to updating the reference using 15 random sites. Call a secondary contrast directionally favorable only when it is positive in both tests. Report all other budgets and methods separately. Do not substitute a better-scoring method for the primary one.

For scale, divide the mean gain at 15 sites by the mean gain at 120 sites with the same coverage and full correction, only when the latter gain is positive. This describes progress toward **one 120-site result on the same assay**. Neither 120 sites nor the earlier within-lab donor benchmark defines a biological ceiling.

## What the model sees

- **Reference.** Fit the multiscale ridge on 9,087 Sprox-seq spots as in the [paired benchmark](night-paired.md). Apply it to the external RNA and coordinates. Freeze each of the seven resulting maps as ranks over that entire section before measuring any external proteins.
- **Sections.** Use the two SpatialGlue tonsil sections for the main comparison. Report the two sequential lymph node sections separately as a tissue shift. Require matching spot barcodes and spatial coordinates for RNA and proteins. All four sections were previously inspected in this project.
- **Hidden tests.** For each section, use 128 paired repetitions per test type with seeds 20261229 through 20261356. Hold out a quarter of spots, either scattered uniformly at random or the nearest spots to a random center. Choose a random pool of 320 other spots. No scoring locations can be bought. Use the [original split and RNA kernel](search-sampling.md) with local RNA ranks and the average ranks of eight neighbors. All models know the entire RNA map.
- **Sites.** Start each strategy at the same five sites. Compare the first 5, 15, 30, 60 and 120 sites within each plan. Random follows the shuffled candidate order. Representative maximizes improvement in similarity to the closest selected profile across the pool. Coverage maximizes the total reduction of model variance across the pool. None of these plans uses incoming protein values.
- **Rank predictions.** Each measured spot gives seven protein signals. Fit kernel ridge regression with penalty 0.25 on ranks computed only among sites acquired so far. The measured-only model directly predicts ranks from those observations. The two reference updates instead learn the difference between measured ranks and predicted ranks restricted to those same sites. Add one quarter or all of that estimated difference to the frozen reference ranks at the test spots.
- **Pairing control.** On the 15 coverage sites, shuffle the complete seven-protein vectors among those positions 16 times. Recompute the full update for each permutation. This preserves relationships among proteins at the original sites but disrupts where they are assigned.

## How to read the scores

Score each protein separately on the identical held-out sites. Use mean Spearman correlation across all seven proteins, repetitions and sections within each tissue, giving each equal weight. A constant map scores zero. Report per-marker and per-section averages, and distributions of paired score changes over masks. Repeated masks vary where we test on the same sections. They do not add independent donors. This mean over protein targets and masked locations differs from the whole-section median in the [earlier transfer test](night-paired.md).

The external assay files contain processed values. GEO describes centered log-ratio normalization and scaling for proteins. Ranking a selected subset avoids using unmeasured labels for the model’s own normalization, but we cannot undo the source processing or simulate measuring only seven antibodies. This replay counts sites, excludes setup and RNA-map costs and makes no claim about turnaround, total cost or what happens in living tissue. A successful result would support testing local assay adaptation on new specimens.

## Reproduce

Follow the [paired data setup](night-paired.md#reproduce), then run the command below. For each mask, the reader verifies barcode and coordinate alignment, reads the seven selected markers only at acquired spots for prediction, and reads test values once all predictions are ready. The tests check that a method’s earlier results are unchanged when other spots are redacted.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_bridge --data data --out runs/night/bridge
```

[Code](../src/space_temp/night_bridge.py) · [All comparisons](../results/night/bridge/summary.csv) · [By section](../results/night/bridge/sections.csv) · [By target](../results/night/bridge/targets.csv) · [Paired gains](../results/night/bridge/paired.csv) · [Budget curve](../results/night/bridge/curve.csv)
