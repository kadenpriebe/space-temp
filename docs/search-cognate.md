# Is the model just reading the gene for each protein?

**Other RNA signals still carry substantial information.** Removing the RNA corresponding to each protein changed the median correlation from 0.699 to 0.688 in a fixed spatial model. We then removed all nine marker transcripts at once. The remaining 13 genes scored 0.645. This is a follow-up check on two donors, and the targets are estimates from protein proximity counts.

| RNA inputs used at every spot | Local only | Four neighbors | Three spatial scales | Three scales, within tiles |
| --- | ---: | ---: | ---: | ---: |
| All 22 genes | 0.621 | 0.666 | 0.699 | 0.656 |
| Only the target's matching gene or genes | 0.299 | 0.458 | 0.555 | 0.387 |
| Remove the target's matching gene or genes | 0.616 | 0.660 | 0.688 | 0.652 |
| Remove all nine marker genes | 0.534 | 0.613 | 0.645 | 0.582 |

The effect varies across targets. In the three-scale model, removing the matched transcript lowered PD1 from 0.669 to 0.616, while CD38 barely changed, from 0.711 to 0.710. Cell type mixtures, anatomy and shared technical effects could all produce predictability without a direct regulatory relationship.

## How the control works

- **Matching genes.** CD3 has two matching subunits in this panel, CD3D and CD3E. The other pairs are CD4/CD4, CD8/CD8A, CD20/MS4A1, CD21/CR2, CD27/CD27, CD38/CD38 and PD1/PDCD1. Removal applies to the focal spot and every neighbor in training and testing.
- **Scaling.** The table uses a shared denominator across all four arms. Divide each RNA count by the total count across the transcriptome after subtracting all nine marker genes. This keeps a removed marker out of the denominator. All arms still require sequencing depth from the broader transcriptome. In a separate check using the original whole-transcriptome denominator, the four-neighbor model with 22 genes reproduces 0.66576.
- **Fixed comparisons.** We used the [original donor split and scoring](benchmarks.md#cross-modal-prediction), with 9,087 spots and three sections. Train on one donor, test on the other and swap. Scores average image correlations within donors, then donors within each target, then take the median over eight targets. Each arm uses ridge regression with penalty 0.005. The spatial versions add the mean of four neighbors or three Gaussian-weighted means with widths of 0.69, 1.45 and 2.75 typical spot spacings. No arm gets a separate tuning run. The [five-model search](search-links.md) is a different comparison.
- **Local variation.** The first three columns use whole-section Spearman correlations. For the last column, draw a grid with tile width eight median nearest-neighbor distances. Subtract each tile's average from the predicted and observed whole-section ranks separately, then correlate the residuals across spots. Held-out protein measurements enter only at scoring. The 13-gene panel scored 0.582 on this measure versus 0.452 for local inputs alone. Tiles can still span multiple cell types and anatomical regions.

## Reproduce

Use the [standard installation](../README.md#run-the-experiments) and download the spatial data once.

```sh
space-temp-fetch --data data
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.cognate_control --data data --out runs/search/cognate
```

[Code](../src/space_temp/cognate_control.py) · [Both normalizations](../results/search/cognate/summary.csv) · [Each target](../results/search/cognate/targets.csv) · [Each donor](../results/search/cognate/donors.csv)
