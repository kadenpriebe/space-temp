# Five readings helped on 27 of 30 previously unseen reporters

**A short history improved forecasts. Nearby cells added little.** When we gave the model five images of the same embryo, it predicted brightness four frames later with 5.83% less error than a trained model given only the current image. Five images also beat two. The winning model summarized earlier values by their mean and spread, so it had no need to know their order.

We trained on 85 genes in the [EPIC developmental archive](night-epic.md) and set aside 30 more. A movie contains a particular fluorescent reporter. This experiment forecasts that reporter's future fluorescence in a tracked nucleus. It cannot tell us what other genes did in that same nucleus. The groups and [thresholds](night-atlas-plan.md) were fixed before training. The [forecast commit](https://github.com/kadenpriebe/space-temp/commit/f9b4dd5d8c1c531e08473b629ddb709816c9d7d2) preceded scoring.

## What passed?

Every row below is compared with the **five-image model, error 0.54539**. The measure is mean absolute error in units of a movie's current interquartile range. We average over cells, then movies within gene, then genes equally. Lower is better. The final column counts reporters with less error using five images than using that row.

| Alternative | Error | Error reduction from five images | Reporters improved |
| --- | ---: | ---: | ---: |
| Carry forward the current brightness | 0.66918 | 18.50% | 28 of 30 |
| Train on a single image | 0.57915 | **5.83%** | 27 of 30 |
| Train on the first and current images | 0.56744 | **3.89%** | 26 of 30 |
| Keep five readings but remove neighbor summaries | 0.54769 | 0.42% | 19 of 30 |
| Reorder the middle three images | 0.54974 | 0.79% | 19 of 30 |
| Average all five signals equally | 0.61178 | 10.85% | 22 of 30 |

- **History passed.** We required 5% less error than both the snapshot and carry-forward and wins over the snapshot on at least 60% of genes.
- **Frequency passed for these schedules.** We required 2% less error than the two-image model and a majority of wins. Both arms span the same four intervals. The five-image arm has more readings and therefore a larger measurement budget.
- **Additional neighborhood information missed.** We required 2% less error than the version without neighbor summaries. That version still has the cell's position, lineage, relative brightness rank and frame normalization. The comparison measures the extra value of local summaries.
- **Timing is unresolved.** The selected model uses current features plus the mean and standard deviation of the five observations. Reordering the earlier readings cannot change those summaries. The independently selected scrambled arm used a different architecture. Its small loss is not evidence of a need for time order.

## How fragile is the result?

The reduction relative to the snapshot ranged from 5.56% to 6.32% when omitting one gene at a time. The median reporter-level reduction was 5.95%. A descriptive resampling interval was **4.08% to 7.69%**. The point estimate cleared 5%, but that interval includes smaller benefits. For the two-image comparison the corresponding interval was 2.39% to 5.35%. For neighbors it was −0.15% to 0.95%.

These intervals resample 29 groups of reporters, merging two that share a date, 10,000 times. They describe variation across observed groups. The models stay fixed and every movie comes from the same archive. Seventeen test genes have only one recording. Recorded dates sometimes differ from filenames. The [split](night-catalog.md) uses both. Four frames can span different amounts of time across movies.

The [fusion split](../results/night/atlas-score/subgroups.csv) matters. For promoter fusions, the error dropped from 0.57695 to 0.54077. For the four genes represented by protein fusions, it dropped from 0.60745 to 0.58989. Simply averaging five readings reached **0.57554** in this latter group. One gene has both types of recording. This small group cannot establish a general advantage over averaging.

## Which cells are we actually forecasting?

Of 8,190 forecasts, 6,509 had the same name continuously through the target with a finite reading. We lost 1,681, including all 192 forecasts in one recording of nhr-25. The other 44 recordings cover all 30 genes. We never substitute daughters for a parent. This evaluation applies to retained tracks.

If every lost track had a meaningful future reading, the difference in absolute errors could never exceed the distance between the two predictions. Using that bound for each missing target, the full-roster gain over the snapshot could be **−0.01965 to +0.07484** in absolute error units. Against two images it could be −0.01457 to +0.05060. Both intervals include a reversal. These worst-case bounds are distinct from the resampling intervals above.

## What is worth building?

For these fluorescence measurements, a simple learned summary of repeated readings is a useful baseline. A static cell measured with noise can also be easier to predict after several observations. Even beating an equal average leaves open whether the model learned to reduce noise, track changing biology or use a mixture of both. To test a richer claim we need a different endpoint, such as a [separate protein measurement](night-endpoint-plan.md).

## Reproduce

The scoring command refits from the [saved development grid](night-atlas-fit.md) and checks every forecast digest before reading held-out targets. Run the full search separately to reproduce the grid.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_atlas_score --data data/EPIC-2011.zip --out runs/night/atlas-score
```

[Code](../src/space_temp/night_atlas_score.py) · [Tests](../tests/test_night_atlas_score.py) · [Decision](../results/night/atlas-score/decision.csv) · [All models](../results/night/atlas-score/summary.csv) · [Comparisons](../results/night/atlas-score/comparison.csv) · [Genes](../results/night/atlas-score/genes.csv) · [Movies](../results/night/atlas-score/movies.csv) · [Missing-track bounds](../results/night/atlas-score/bounds.csv)
