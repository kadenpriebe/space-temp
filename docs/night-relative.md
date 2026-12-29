# Does relative depth repair transfer?

**Only partway.** Measuring cell depth and spacing relative to the rest of the movie reduced error on the ten additional movies from 0.21500 to 0.19931. A simple average of two reporter readings still did better at 0.18186. The simplest forecast, keeping the latest reading, did best when every scorable track got equal weight.

The [plan](night-relative-plan.md) defined the primary model before fitting. It converts depth and spacing changes to ranks among every eligible track at hour 4. It then fits the same [nonlinear correction](night-curvature.md) on the same training movies. The measured target is hour 8 reporter brightness divided by the median at hour 4. Each entry is mean absolute error. Lower is better.

| Model | Original movie | Original date | Extra by prefix | Extra by date | Extra by track | WKS220 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current reading | 0.19283 | 0.19283 | 0.19181 | 0.19032 | **0.17286** | **0.41621** |
| Two-reading average | 0.15292 | 0.15292 | **0.18186** | **0.18121** | 0.18677 | 0.42501 |
| Raw geometry | **0.14289** | 0.14404 | 0.21500 | 0.21628 | 0.22528 | 0.42489 |
| Cap values at training limits | 0.14309 | **0.14293** | 0.21140 | 0.21351 | 0.22148 | 0.42197 |
| Relative depth only | 0.14983 | 0.14544 | 0.20439 | 0.20408 | 0.21103 | 0.43572 |
| Relative spacing only | 0.14325 | 0.14522 | 0.21000 | 0.21270 | 0.22165 | 0.42548 |
| **Both relative** | 0.15016 | 0.14740 | 0.19931 | 0.20066 | 0.20776 | 0.43628 |
| Both standardized by movie | 0.14736 | 0.14426 | 0.19991 | 0.19995 | 0.20539 | 0.43560 |
| Both relative, linear only | 0.15043 | 0.14754 | 0.19524 | 0.19716 | 0.20484 | 0.43389 |
| Both relative, shuffled training errors | 0.16205 | 0.17009 | 0.18881 | 0.18760 | 0.19287 | 0.42126 |

The relative model missed the original movie goal of 0.14148, passed the date limit of 0.15135 and failed the transfer criterion. A single within-movie shuffle of training errors even outperformed it on every additional weighting. The geometry rule is not reliable enough to recommend for a new recording.

The original tests each score 56 of 112 forecast tracks. The extra columns share 126 of 153 tracks and differ only in [weighting](night-weighting.md). WKS220 contributes 76 of 91 tracks from a separate series. These familiar recordings cannot establish whether depth affects imaging, tracking or biological state.

## Reproduce

After the [data setup](night-reliability.md#reproduce), run

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_relative --training data/tracks --data data/perturbations
```

[Code](../src/space_temp/night_relative.py) · [Tests](../tests/test_night_relative.py) · [Every movie](../results/night/relative/folds.csv) · [Group means](../results/night/relative/summary.csv) · [Decision](../results/night/relative/decision.csv)
