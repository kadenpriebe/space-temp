# Can RNA profiles predict proteins better near tissue boundaries?

**The new 22-gene model missed the target.** Using RNA similarity to refine a spot’s neighborhood and testing nonlinear predictors gave 0.70263, slightly below the existing 0.70607. Selecting 106 more genes from the training donor helped more. The wider model improved both donor medians, with most of the improvement in A+B.

| RNA inputs | Overall | Hold out A+B | Hold out D | Within tiles |
| --- | ---: | ---: | ---: | ---: |
| Original 22 genes, previous ensemble | 0.70607 | 0.69675 | 0.73879 | 0.66063 |
| Same 22, new search | 0.70263 | 0.69473 | 0.73896 | 0.65909 |
| Same 22 plus total RNA | 0.69849 | 0.70146 | 0.73351 | 0.65760 |
| Total RNA alone | 0.15907 | 0.13503 | 0.16227 | 0.15480 |
| 128 genes, new search | **0.73984** | **0.77877** | **0.74202** | **0.71226** |

Scores are rank correlations across locations. Higher is better. The overall score combines donors before taking the median over proteins, so it can fall outside the range of the two donor medians. The last column repeats the [local variation check](search-cognate.md) after removing average ranks within small spatial tiles.

## What the wider panel bought

Six of eight protein estimates improved over the previous ensemble. CD38 rose from 0.717 to 0.815. CD8 fell from 0.676 to 0.644 and PD1 fell from 0.674 to 0.630. A panel that helps on average can lose information about specific markers.

With 128 genes, using the RNA at each spot alone reached 0.70257. A separate comparison restricted to linear spatial predictors reached 0.74626. We report the original selection rule in the table even though the simpler comparison looked better on these donors. Both panels use total RNA across the full transcriptome as the denominator. We cannot infer how a targeted instrument with only 22 or 128 channels would perform.

This is a map of relative signals derived from protein proximity counts. The extra genes include immunoglobulin and mitochondrial transcripts. Coarse anatomy, local cell mixtures and technical variation could help predict the readout. Only two donors are available, and the wider panel was chosen separately in each fold.

## Decision rule fixed before the new outer scores

Reuse all 9,087 locations, the original two donor folds A+B and D, and the same eight protein abundance estimates from [the first model search](search-links.md). Score Spearman by protein and image, then average images within each donor, average donors within each protein and take the median across proteins.

**Primary test.** Supply exactly the original 22 RNA proportions and within-image distances. No absolute positions, RNA depth feature or additional genes enter this arm. Fit the five highest ranked spatial candidates in the training donor and average their within-image rank predictions. Count this as a win only at a median of **at least 0.72107289** and a higher median in each donor than the original five-model ensemble (A+B 0.69675092 and D 0.73878662). Refit the original ensemble in each fold to verify the comparison. This is an exploratory test on donors already used for development.

**How we choose models.** In the A+B training donor validate A and B in turn. With D as the training donor, use the original four quadrants in turn. Split before computing ranks or neighborhoods. Rank candidates by median across proteins of the mean validation correlations. Use a shared ranking over proteins and stable ties. Compare four spatial encodings, three predictors (linear and two Gaussian kernel widths added to a linear model) and seven ridge penalties. Neighborhoods use one of two RNA transforms, with either ordinary spatial weights or weights that favor neighbors with similar RNA profiles. Also report linear-only, ordinary-weight, similarity-weight and local RNA comparisons. The local model sees the RNA vector at each site without neighboring values.

**Secondary tests.** Repeat the model choice with a depth feature, depth alone and a wider 128-gene panel. Extend the 22 markers with 106 transcripts exhibiting strong spatial autocorrelation in the training fold. Fit this selection again inside each validation split. These change the input information and cannot satisfy the primary target. Compare within-tile residual correlations as an exploratory check for coarse spatial composition.

## Implementation

- **Neighbors.** Scale distances by median nearest-neighbor spacing. For each spot, combine its own profile with three weighted averages over up to 95 other sites. The Gaussian widths are 0.69, 1.45 and 2.75 spacings. The adaptive version downweights neighbors that differ from the spot in lightly smoothed RNA ranks. Here adaptive means weighting an existing map. There is no new measurement or feedback.
- **Model.** Use RNA ranks or standardized log values and standardize the neighboring means within each image. Compare a linear model with two versions that append Gaussian kernel features using a Nyström approximation. Draw at most 256 anchor sites from training images alone. Give each training image the same weight. Fit ridge regression to ranks and average predicted ranks for the top five models. The full visible RNA map is available at inference.
- **Panel.** Among non-panel genes, take the 2,048 most abundant by average relative expression on training images. Score log-transformed proportions by spatial autocorrelation using each site's six nearest neighbors. Keep the top 106 genes. The two training folds selected 74 of these in common. Neither the protein outcomes nor the held-out RNA enter this gene selection.

## Reproduce

After [installing the package](../README.md#run-the-experiments), run the following commands. The analysis only reads the checked Sprox-seq archive.

```sh
space-temp-fetch --data data
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_rna --data data --out runs/night/rna
```

[Code](../src/space_temp/night_rna.py) · [Overall scores](../results/night/rna/summary.csv) · [Donors](../results/night/rna/donors.csv) · [Targets](../results/night/rna/targets.csv) · [Selection grid](../results/night/rna/search.csv) · [Training-selected genes](../results/night/rna/panel.csv)
