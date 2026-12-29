# Which 22 RNA signals would we measure?

**The supervised redesign gained 0.00977, short of the 0.015 target.** It improved both donor medians and beat all 64 expression-matched controls. The gains varied by protein. Only seven of the 22 supervised choices were common to the two training donors.

| How we choose 22 genes | Full RNA denominator | Hold out A+B | Hold out D | Only the selected genes in the denominator |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.70175 | 0.69185 | 0.73046 | 0.69107 |
| Spatial patterns | 0.67392 | 0.66872 | 0.70059 | 0.65499 |
| Expression controls for spatial patterns | 0.58350 | 0.56334 | 0.65068 | 0.57349 |
| Supervised | **0.71152** | **0.70165** | **0.74596** | **0.70013** |
| Expression controls for supervised | 0.57666 | 0.55497 | 0.60933 | 0.56466 |
| Keep nine marker transcripts, learn the rest | 0.69707 | 0.68083 | 0.72878 | 0.67654 |

The first three columns use total RNA per spot from the full transcriptome. Only the last column uses the 22 chosen genes for normalization at inference. The model uses neighboring RNA in every row. The control rows show the median over random panels. All values are Spearman correlations. The overall score takes the median across proteins after combining both donors, so it can lie outside the two donor medians.

## Does an improved median help every marker?

Four of the eight protein estimates got worse. With a full RNA denominator, CD38 improved from 0.710 to 0.798, while PD1 dropped from 0.668 to 0.605. The mean across the eight proteins barely changed, from 0.71236 to 0.71309. With panel-only normalization, the mean fell from 0.70763 to 0.70619. These are follow-up diagnostics. Decide which proteins matter to an application before optimizing the panel.

The 95th percentile of the matched supervised controls was 0.64027 with a full RNA denominator. The original panel also cleared that threshold. Expression matching alone leaves room for important differences in tissue organization. For the supervised controls, median absolute differences in log2 mean expression were 0.022 and 0.016, taking the median within each draw and then across draws for A+B and D respectively. The largest single discrepancy was 0.880. For the spatial controls the largest was 2.154. These matches are approximate.

The [previous 0.70607 score](search-links.md) used a different ensemble. Here we keep the model constant across gene choices. Selecting a panel still requires training RNA from many genes and representative protein measurements for supervision. The panel-only test uses full-transcriptome sequencing data with hidden genes removed during prediction. A real targeted assay could change the measurements.

## Decision rule fixed before scoring the redesigned panels

The [first comparison](night-rna.md) added 106 genes and improved the median. Here the question is whether **changing which 22 genes we use** helps. This is a new task. The original challenge keeps the identities of all 22 genes fixed.

Withhold one whole donor, choose 22 genes once from the remaining donor, then score the same eight protein estimates on the held-out donor. Swap donors. Use only the training donor for gene choice, even for measurements of abundance or spatial structure. Use the same predefined model for all panels. Perform no parameter tuning.

- **Original.** Keep the 22 genes in the first experiment.
- **Spatial.** Choose 22 different spatial patterns using only training RNA.
- **Supervised.** Choose 22 genes that together help explain the eight protein readouts on training tissue.
- **Anchored.** Keep the nine RNA markers corresponding to the eight proteins. Choose 13 more by the supervised rule.
- **Controls.** For each spatial and supervised panel, draw 64 comparison panels matched approximately to the training expression of its genes. Draw each panel before looking at test tissue.

The primary contrast compares the supervised panel with the original panel under the same fixed spatial model and full-library normalization. Require a gain of at least 0.015 in median correlation, improvement in both donor medians and a score above the 95th percentile of its matched controls. This is an exploratory benchmark. The percentile is a descriptive comparison of gene sets. It does not supply additional biological replicates.

As a sensitivity test, use only the sum over the chosen genes to normalize each spot, including during prediction on the new donor. The same panels stay fixed. Also test local-only predictors for the four structured choices and compute within-tile correlations for the spatial model.

## How the panels are selected

1. Include the original 22 genes and the 4,096 most abundant others by average library-normalized expression in the training images. Rank their expression within each training image. Give every image equal weight.
2. For each candidate, blend its RNA rank equally with the mean RNA rank of its six nearest neighbors. Give each resulting column unit length. Measure spatial autocorrelation separately using the original ranks and their neighboring means.
3. For the spatial panel, repeatedly pick the gene maximizing autocorrelation times the fraction of its blended variation unexplained by earlier picks. For supervised selection, sum squared correlations between each candidate and residual protein ranks across the eight targets. Divide by the candidate’s unexplained fraction plus 0.1. After each choice, project out its contribution before starting the next step. For the anchored panel, start those projections with the nine known markers.
4. For controls, exclude the chosen genes. Match each to a different gene among the 12 closest by log mean expression, sampling with weights that fall exponentially with absolute log2 difference, on a scale of 0.1. Match the most abundant genes first. Rarely, a very abundant gene can have no close match. Report discrepancies by donor.
5. For each panel and both normalization rules, fit the same multiscale rank model. Include neighboring means at widths 0.69, 1.45 and 2.75 spot spacings. Average predicted ranks over **all six** penalties from the first search without selecting a penalty. Compute correlations per protein and image, average images within donors and donors within each protein, then take the median over the eight proteins.

## Reproduce

After [installation](../README.md#run-the-experiments), run the following commands. The two donor folds use random seeds 301 and 302. A control draw pairs one independently generated panel for each donor before scoring the combined result.

```sh
space-temp-fetch --data data
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_panel --data data --out runs/night/panel
```

[Code](../src/space_temp/night_panel.py) · [Scores](../results/night/panel/summary.csv) · [Donors](../results/night/panel/donors.csv) · [Protein targets](../results/night/panel/targets.csv) · [Selected genes](../results/night/panel/panels.csv) · [Random panel scores](../results/night/panel/controls.csv) · [Expression match diagnostics](../results/night/panel/matching.csv)
