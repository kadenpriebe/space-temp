# What if another donor already tells us where the proteins are?

Suppose the lab has a complete RNA map of a new tissue and a previous donor with both RNA and protein measurements. Before buying a single protein reading on the new tissue, use the other donor to predict its protein map. **How much better can we do with 15 readings per image?**

The reference alone scored **0.72002**. Adding 15 randomly chosen sites raised the score to **0.72518**. Planning where to place them raised it to **0.72621**. Most of the gain came from having some observations. Choosing their locations contributed about **0.001** on this scale.

## Separate three decisions

The score is mean Spearman correlation across the eight protein estimates, averaged equally over two ways of hiding spots. Higher is better. For every row with measurements we use the same first five random sites, then choose ten more. The reference column uses a quarter-strength correction.

| How we choose the sites | No reference donor | With a reference donor |
| --- | ---: | ---: |
| Zero protein measurements on the new tissue | No model in this comparison | 0.72002 |
| Random | 0.63136 | 0.72518 |
| Spread out in space | 0.62812 | 0.72525 |
| Choose representative RNA profiles | 0.66522 | 0.72616 |
| Plan for broad coverage of RNA profiles | 0.67361 | 0.72621 |
| Replan using observed prediction errors | 0.67282 | 0.72625 |
| Replan using errors in the reference | Requires reference | 0.72619 |

1. **Is it worth measuring at all?** The reference alone beat every approach trained only on the 15 sites. Adding a small correction improved the average by 0.00619 for planned coverage. The improvement was 0.00813 for donor A+B and 0.00425 for donor D.
2. **Where should the readings go?** With no reference, the coverage plan gained 0.04225 over random. With the reference and the small correction, it gained 0.00103. A simple representative batch scored nearly the same as coverage.
3. **Must we wait for each result?** Neither feedback rule showed a clear advantage over planning the whole batch up front. A few ten-thousandths on reused data cannot establish superiority or equivalence.

## What if we trust the new measurements more?

| Reference plus planned coverage | Scattered test spots | Hidden region |
| --- | ---: | ---: |
| Reference alone, zero sites | 0.72014 | 0.71989 |
| Quarter correction, 15 sites | 0.72811 | 0.72430 |
| Full correction, 15 sites | 0.73127 | 0.71626 |

Giving the correction full weight helped on scattered spots and hurt in a hidden region relative to the reference alone. Both strengths were examined on these data. The smaller correction is a sensitivity analysis and has no independent validation.

## How the test works

- **Reference.** Fit the [five-model ensemble](search-links.md) on the other donor. Rank its estimates across the full image using RNA and locations alone. Freeze those predictions.
- **Replay.** Reuse the [sampling experiment](search-sampling.md) with the same candidate pools, hidden locations and RNA similarity model. For each protein, rank the observed values and separately rank the reference predictions among those same acquired sites. Use the kernel regression to estimate this rank difference at hidden spots. Add a quarter or all of the estimated correction to the frozen predictions.
- **Feedback.** The extra exploratory policy weights coverage toward profiles similar to places where the reference got the ranks wrong. The original feedback policy uses leave-one-out errors among the acquired observations. Neither sees outcomes at the scoring sites.
- **Scoring.** Average correlations across targets, 32 masks per type, images within a donor, donors and finally mask types. The [cross-modal score](search-links.md) of 0.706 uses whole images and a median across targets. It cannot be compared directly with the zero-site score here.

These are the same three tonsil sections from **two donors**. A site buys eight estimates derived from protein proximity counts. The full RNA map and the historical donor are assumed available. No costs, acquisition delays or changes in living tissue were measured. The results describe a replay on static maps. They cannot establish the value of repeatedly measuring a living organoid.

## Reproduce

After the [standard setup](../README.md#run-the-experiments), run the following from the repository root.

```sh
space-temp-fetch --data data
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.calibration --data data --out runs/search/calibration
```

[Code](../src/space_temp/calibration.py) · [Scores for 0, 5, 6, 10 and 15 sites](../results/search/calibration/summary.csv) · [Results for each donor](../results/search/calibration/donors.csv)
