# Where should the next ten readings go?

Imagine having a complete RNA map and only five protein measurements. You can measure ten more locations. Spreading them out might miss a rare pattern, while sampling similar places repeatedly could waste the budget.

This replay asks whether an algorithm can place a batch of readings more effectively than a simple rule. **It separates the value of placement from the value of feedback.**

![Comparison of evenly spaced, random and guided measurements, with separate test spots.](figures/sampling-test.svg)

## The same protein predictor with six ways to choose spots

Using a spot’s RNA and the average RNA of its eight nearest neighbors, predict eight protein abundance proxies from [three tonsil sections](benchmarks.md#cross-modal-prediction). Start with five random spots in each image. Compare how well predictions rank hidden sites from lowest to highest signal after ten more readings. Higher is better.

| How we pick the ten sites | Scattered test spots | Hidden region |
| --- | ---: | ---: |
| Random | 0.64473 | 0.61799 |
| Spread sites far apart | 0.63951 | 0.61673 |
| Pick representative RNA profiles | 0.67855 | 0.65190 |
| Pick the most uncertain spot | 0.65090 | 0.62876 |
| Cover as much uncertainty as possible in one batch | 0.69015 | 0.65707 |
| Adjust coverage after each result | 0.69023 | 0.65541 |

**Placement helped. Feedback added little here.** Even the simple representative batch captured about 80% of the benefit of uncertainty coverage over random sampling, averaging both masks equally. The coverage plan beat random on 31 of 32 scattered masks and 27 of 32 region masks after donor balancing. These repeats reuse the same two donors.

What about a smaller budget? With five extra spots, coverage scored 0.65148 and 0.61320. With ten extra, random scored 0.64473 and 0.61799. One comparison went each way. This is a reason to test a smaller batch on fresh specimens. The difference in spot count alone cannot establish savings.

## How the replay works

- **What is visible.** All locations have the input map. The RNA inputs are 22 signals normalized by total RNA. Each acquired site reveals eight proximity-based protein estimates, scaled by all retained read pairs. In the other study, eight protein markers guide sampling of 189 mass channels in pooled regions. A site is a full panel, and the two assays have different units. This simulation ignores the cost of obtaining the full input map, overhead and effects of repeat sampling.
- **What stays hidden.** Reserve about a quarter of each image, either scattered or nearest a randomly chosen point. Only observed input features are available at those sites. Keep up to 320 other sites in a randomly permuted candidate pool. Every strategy starts with the first five in that pool. No target value in the scoring set can influence any selection, normalization of measured labels or fit.
- **How we predict.** Use kernel ridge regression on ranks within the acquired sites. Similarity is an exponential of negative squared distance divided by median squared distance in the pool. For coordinates we multiply that denominator by 0.22. The diagonal penalty is 0.25. The profiles model averages the similarities of local input ranks and mean neighbor ranks. The mixed model also averages in coordinate similarity. An XY control uses only coordinates.
- **How we choose.** Spacing maximizes distance to the nearest acquired site. Representativeness maximizes improvement in similarity to the nearest representative. Uncertainty maximizes posterior variance. Coverage maximizes expected reduction in total posterior variance across the candidate pool. These rules can place the entire batch up front. Only the adaptive variant reweights coverage using local leave-one-out prediction errors on acquired ranks as observations arrive.
- **Scoring.** Average Spearman correlation across targets, then across 32 masks, images within each donor and donors. Constant predictions or targets score zero. We use means across targets here, unlike the median in the cross-modal benchmark. We ran both mask types, all three input representations and all six policies. The table shows the profiles comparison. Follow-up controls and the expanded model grid were added after the first replay.

## Does it generalize to chemical signals?

The answer changes with the assay. We picked the reconstruction model and policy on the other donor by mean score over both masks at ten extra sites. For protein estimates, the selected guided policy was profile coverage in both folds. For mass channels, both folds selected mixed-input uncertainty. It barely differed from spreading sites apart on scattered tests (0.7548 vs 0.7553) and improved the region test slightly (0.5451 vs 0.5315). The [location-only control](search-links.md) is an important caution about interpreting this result.

## Reproduce

After installing the package and fetching the [standard spatial inputs](../README.md#run-the-experiments), run

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.sampling --data data --out runs/search/sampling
```

[Code](../src/space_temp/sampling.py) · [All budgets and models](../results/search/sampling/summary.csv) · [Donors](../results/search/sampling/donors.csv) · [Selections](../results/search/sampling/selected.csv) · [Paired mask wins](../results/search/sampling/wins_vs_random.csv)
