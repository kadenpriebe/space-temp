# How much do five images buy us at an earlier stage?

**Five readings captured 99.4% of the improvement from seventeen readings at four frames ahead and 92.1% at eight.** Both met the [planned targets](night-anchor-plan.md) on average. Variation across genes was too large to reliably put the two schedules within 2% of each other. Five evenly spaced readings also scored slightly better than the particular five we chose.

The task was to predict how bright a fluorescent reporter would be in each tracked nucleus of a developing worm embryo. Each [EPIC recording](night-epic.md) follows an individual reporter. The 30 test genes come from separate experiments. We trained on 153 recordings of 85 other genes and [locked both sets of forecasts](https://github.com/kadenpriebe/space-temp/commit/e275475f725b2770cad69873003746bef94c8ddf) before scoring.

## What did we give the model?

We stopped each movie at the first frame with at least 100 named nuclei. The [earlier experiment](night-spacing-score.md) suggested taking four recent images, including the current one, and adding a single reading from 16 frames ago. We call this the **anchor** schedule. This time we gave each schedule the [same network architecture](night-anchor-fit.md) and trained separately for each forecast horizon. The network sees brightness, position, size, lineage and neighborhood features at each selected frame.

| Inputs | Frames ago | Error four ahead | Error eight ahead |
| --- | --- | ---: | ---: |
| Carry forward current brightness | 0 | 0.7505 | 0.9667 |
| Trained snapshot | 0 | 0.6628 | 0.8267 |
| Four recent | 0, 1, 2, 3 | 0.6446 | 0.7869 |
| Five consecutive | 0, 1, 2, 3, 4 | 0.6443 | 0.7550 |
| Five evenly spaced | 0, 4, 8, 12, 16 | 0.6171 | 0.7294 |
| **Five with an early reading** | **0, 1, 2, 3, 16** | **0.6231** | **0.7349** |
| All seventeen | 0 through 16 | 0.6229 | 0.7270 |

Lower is better. Each error is the mean absolute difference between predicted and observed brightness, divided by the range between the 25th and 75th percentiles of brightness in the current frame. We average nuclei within each movie, movies within each gene, then give each gene equal weight. Frame durations can differ across recordings.

## Did five recover most of the gain?

We measured how much the anchor reduced error from the trained snapshot and divided that by the reduction from all seventeen. For example, at four frames the anchor cut error by 5.98% and seventeen readings cut it by 6.01%. The 99.4% above measures the share of that gain.

| Planned check | Target | Four ahead | Eight ahead |
| --- | ---: | ---: | ---: |
| Error reduction from seventeen vs snapshot | ≥5% | 6.01% | 12.06% |
| Share recovered by the anchor | ≥80% | 99.4% | 92.1% |
| Anchor error divided by seventeen-image error | ≤1.02 | 1.0004 | 1.0109 |
| Genes where the anchor beat the snapshot | ≥18 of 30 | 21 | 19 |
| **Average recovery** | | **Pass** | **Pass** |
| Recovery after calibration | Pass | Pass | Pass |
| 95th percentile of the error ratio on resampling | ≤1.02 | 1.0238 | 1.0632 |
| **Robust recovery** | | **Miss** | **Miss** |

**Why the caution?** The anchor beat seventeen on just 15 and 16 genes. To see how sensitive the result was to the particular genes in the study, we drew 10,000 new samples from 29 groups of genes, keeping genes recorded on the same dates together. In both columns the upper end of the error ratios exceeded our limit. The check describes these recordings only.

We also used training data to correct systematic errors in the predicted change. After this calibration the anchor recovered 95.2% and 115.2% of the gain. The second value exceeds 100% because the calibrated anchor beat the calibrated seventeen-image model. Separate [prediction intervals](../results/night/anchor-score/coverage.csv) intended to cover 80% of outcomes covered 76.7% and 81.6% for the original anchor.

**Does the timing matter?** The anchor reduced error relative to five consecutive images by 3.28% and 2.67%, with wins on 21 and 20 genes. It also beat the four recent images alone. But it had 0.99% and 0.75% *higher* error than five evenly spaced images, with wins on just 14 and 15 genes. Our timing test required at least a 2% reduction and 18 wins against each five-image alternative. It missed at both horizons.

## Which nuclei could we follow?

Of 4,517 named nuclei in 45 test movies, 4,131 had five consecutive observations and only 2,449 had all seventeen. Every method, including the snapshot, predicted those same 2,449 nuclei. A break in the name ends a track. We never substitute a daughter for its parent.

| Frames ahead | Nuclei scored | Share of forecasts | Movies scored | Genes scored |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 2,058 | 84.0% | 45 | 30 |
| 8 | 1,225 | 50.0% | 44 | 30 |

**The choice of tracks can reverse the ranking.** At four frames, restricting the comparison to the 1,225 nuclei still visible at eight changes the anchor's error to 0.5533 versus 0.5717 for seventeen. This selects tracks using future information, so it is only a diagnostic.

If a missing nucleus still had a meaningful future brightness, the two models' absolute errors could differ by at most the distance between their predictions. Applying that bound to every lost track puts the possible advantage of the anchor over seventeen between −0.0407 and +0.0394 at four frames and between −0.2220 and +0.2257 at eight. Either model could lead. A cell that divided may have no single future value.

## What this means for Space-Temp

Sparse reporter sampling looks worth testing when cell identity can be tracked separately. This replay still assumes continuous tracking. It cannot tell us how much microscope time or light exposure five readings would save, or whether the gain reflects less measurement noise or changing biology.

The new [time windows](../results/night/anchor-score/windows.csv) have no frames in common with the 200-nucleus experiment in any of the 198 movies. Both studies still use the same recordings, selected for reaching that later stage. An independent test would need new recordings.

## Reproduce

After [setup](../README.md#run-the-experiments), use the [same software versions](night-atlas-fit.md#reproduce) to reproduce the seven-decimal forecasts. The scorer rebuilds and checks both sets of forecasts before reading test outcomes. The [training instructions](night-anchor-fit.md#reproduce) also cover the separate stage screen.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m space_temp.night_anchor_score --data data/EPIC-2011.zip
diff -r results/night/anchor-score runs/night/anchor-score
python -m unittest discover -s tests -p 'test_night_anchor*.py'
```

[Code](../src/space_temp/night_anchor_score.py) · [Tests](../tests/test_night_anchor_score.py) · [Decisions](../results/night/anchor-score/decision.csv) · [All methods](../results/night/anchor-score/summary.csv) · [Per gene](../results/night/anchor-score/genes.csv) · [Per movie](../results/night/anchor-score/movies.csv) · [Track losses and bounds](../results/night/anchor-score/retention.csv)
