# Does RNA predict which probes pair up?

**The original score measures relative marker abundance.** We randomly reassigned probe partners at every spot while preserving each probe's totals. All 72,696 targets stayed exactly the same. An exploratory test that scores individual pairs found a small signal after adjusting for abundance.

## Why the original score stays fixed

Each Sprox-seq spot has a table of 32 first probes by 32 second probes. Take a marker A. Add its row total and column total, then divide by all pairs at the spot. An A→A pair contributes twice. In this toy example, A→B doubles while A still appears six times as the first probe and five times as the second.

| Assignment | A→A | A→B | B→A | B→B | A score |
| --- | ---: | ---: | ---: | ---: | ---: |
| First | 4 | 2 | 1 | 3 | 11/10 |
| Second | 2 | 4 | 3 | 1 | 11/10 |

Any reassignment keeping these totals fixed preserves the score. In [three tonsil sections](../results/night/margins/sections.csv), median total variation between observed and randomized pair frequencies was 0.343, 0.343 and 0.352. That means about a third of the probability mass moved between pair categories. With either assignment the [same two models](../results/night/margins/abundance.csv) scored 0.62054 using local RNA and 0.69845 adding nearby RNA. The [earlier ensemble](search-links.md) also uses these eight targets. Its 0.70607 cannot establish partner prediction.

## Score the pairs directly

We tested all 56 directed pairs of different markers among CD3, CD4, CD8, CD20, CD21, CD27, CD38 and PD1. Direction denotes probe order. We refit each model on observed or randomized targets and scored the corresponding targets in the other donor.

| Target | Partners | Local RNA | Add neighbors | Local within bins | Add neighbors within bins |
| --- | --- | ---: | ---: | ---: | ---: |
| Pair frequency | Observed | 0.245 | 0.306 | 0.042 | 0.060 |
| Pair frequency | Randomized | 0.271 | 0.316 | 0.042 | 0.050 |
| Conditional percentile | Observed | 0.143 | 0.158 | 0.024 | 0.039 |
| Conditional percentile | Randomized | 0.000 | −0.001 | 0.000 | −0.001 |

**Simple pair frequencies remained predictable after randomization.** Abundant probes can meet often by chance. The conditional percentile measures how unusual each count is under random pairing given both probes' totals. Its spatial score fell from 0.158 to 0.039 when comparing spots of similar abundance and depth. Adding neighbors improved this last score for 44 of 56 pairs. The two donor medians were 0.035 and 0.039.

These exploratory results come from two familiar donors. Pairs share probes and many counts are zero or one. Coarse bins leave differences in cell mixtures, capture and probe efficiency. A residual signal could have technical or biological origins. This analysis cannot establish physical binding.

## How to reproduce the comparison

- **Control.** Keep all 32 row and column totals at each of 9,087 spots. Draw one random table per spot with SciPy's Patefield algorithm, seed 510927, in section order A1, B1, D1. The control preserves each probe's spatial abundance map.
- **Targets.** For count $k$, total pairs $N$, row total $a$ and column total $b$, use frequency $k/N$ or percentile $P(K<k)+U P(K=k)$ where $K$ is hypergeometric with population $N$, $a$ successes and $b$ draws. Uniform random $U$ breaks discrete ties. Average correlations over 12 shared tie draws, seeds 179500 through 179511. These are repeat computations on the same donors.
- **Prediction.** Train on A1+B1 and test on D1, then swap. Fit ridge regression to within-section ranks with penalty 0.005 and equal training-section weights. Rank 22 RNA signals normalized by full transcript counts within each section. The spatial model adds Gaussian means of those ranks over 59 neighbors at widths of 0.69, 1.45 and 2.75 median nearest-neighbor spacings.
- **Scoring.** Calculate Spearman correlation per section and target. For the within-bin check, group spots by section-specific quintiles of $a/N$ and $b/N$ and quartiles of $N$. Subtract each group's means from predicted and measured section ranks and correlate the residuals. Held-out probe measurements enter scoring only. Average sections within donor and donors within target, then take the median across targets.

After [installation](../README.md#run-the-experiments), fetch and verify only the [GSE304749](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE304749) [archive](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE304nnn/GSE304749/suppl/GSE304749_RAW.tar). The [loader](../src/space_temp/transfer.py) follows the [authors' probe corrections](https://github.com/jjxia955/Spatial-Prox-seq/tree/main/paper_code). The recorded run used NumPy 2.3.5, SciPy 1.17.0 and pandas 2.2.3.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_margins --fetch --data data --out runs/night/margins
python -m unittest discover -s tests -p 'test_night_margins.py'
```

[Code](../src/space_temp/night_margins.py) · [Summary](../results/night/margins/summary.csv) · [Donors](../results/night/margins/donors.csv) · [Pairs](../results/night/margins/pairs.csv) · [Tie draws](../results/night/margins/draws.csv)
