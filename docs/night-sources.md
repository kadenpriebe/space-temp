# Would a second training movie help more than a second reading?

**Training on two movies from the same condition cut forecast error by 10.4% compared with training on one. Simply averaging the cell’s first and current readings still beat the two-movie model by recording date.** More training data helped the model. They did not justify this adjustment to a forecast a scientist could make without fitting anything.

This comparison asks how to spend a data collection budget. We changed which movies the [same geometry model](night-curvature.md) trained on. We kept the ten test movies, the hour 4 cutoff and the hour 8 target. The model predicts Axin2 reporter brightness, which can also change with imaging conditions. We fixed the [comparison](night-sources-plan.md) before the new fits. These data were already familiar.

## What changed when we matched the condition?

For each test date, take one movie from each of two other dates. Try every such combination. Fit separately each time, score it and average the errors. Each date pair receives one vote. Movies sharing a training date divide that date's weight. For the one-movie test, use one date at a time and divide its weight in the same way.

For the simplest learned correction, subtract the two-reading prediction from the observed future brightness on each training track. Average these signed differences within each training movie, then give the movies equal weight. Add that single number to each new forecast.

The numbers are mean absolute errors in units of the hour 4 median. Lower is better. The first three columns give test dates equal weight. The final column gives each scored track equal weight.

| Forecast | All 7 dates | Ablation, 4 dates | Ablation plus palbociclib, 3 dates | All 126 tracks |
| --- | ---: | ---: | ---: | ---: |
| Current brightness | 0.19032 | **0.21785** | 0.15361 | **0.17286** |
| Two readings, no fitting | **0.18121** | 0.21947 | **0.13020** | 0.18677 |
| One movie, same condition | 0.21702 | 0.26762 | 0.14956 | 0.22090 |
| **Two movies, same condition** | **0.19452** | 0.24052 | 0.13320 | 0.19444 |
| Two movies, other condition | 0.18576 | 0.22236 | 0.13696 | 0.19530 |
| Two movies, original group | 0.22553 | 0.25647 | 0.18429 | 0.23503 |
| Two matched movies, add only the mean signed error | 0.19135 | 0.23382 | 0.13473 | 0.18498 |

The second matched movie improved the score on five of seven dates. The matched pair beat all three planned alternatives together on **two of seven dates**, below the required four. It missed the required 5% improvement and lost to the two-reading average in both conditions. Even the direction of the comparison with the other condition changed when we weighted tracks equally.

A post hoc check showed how much a single date mattered. If we leave rnd384 and its nine scored tracks out of the test-date average while keeping the training sets fixed, the pair beats averaging by 0.00166. Dropping any other date leaves it behind. We keep all seven dates in the result.

## What if we used all the other movies?

These additional comparisons change the amount and mix of training data. The table excludes every movie from the test date and uses date-level averages over the same seven test dates.

| Training pool | Geometry adjustment | Add only the mean signed error |
| --- | ---: | ---: |
| Three original movies | 0.21628 | 0.18826 |
| All available movies from the same condition | 0.18469 | 0.18710 |
| All available additional movies | 0.17963 | 0.18141 |
| All available original and additional movies | 0.17813 | **0.17706** |

With the largest pool, the geometry model beat the two-reading average on four dates. Adding just one number to the two-reading forecast gave slightly lower mean error than the full geometry model. The evidence for more training examples is stronger here than the evidence for a complicated adjustment. None of these controls can replace the comparison specified in advance.

## What is held out?

- We used 153 eligible tracks from ten additional movies. Only 126 had an hour 8 outcome. We excluded the entire test date from training, including both rnd423 and rnd432 when either was tested. WKS220 did not enter this comparison.
- We know the recording dates. We do not know how many independent donors they represent. The two conditions were recorded in different years and the number of training tracks varies by movie. This analysis cannot attribute differences to a drug or to any one biological mechanism.
- The [original development scorecard](night-scorecard.md) tests a fixed training protocol on three other movies. The scores above use different training sets and cannot change that verdict. The ten movies now serve as development data.

## Reproduce

Use the [movie input setup](night-benchmarks.md). Then run the following commands at the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m space_temp.night_sources --training data/tracks --data data/perturbations
diff -r results/night/sources runs/night/sources
python -m unittest discover -s tests -p test_night_sources.py
```

The code checks the earlier per-movie errors for the two simple forecasts and the correction trained on all three originals. An independent implementation reproduced 90 movie-level scores to eight decimals. The [individual fits](../results/night/sources/fits.csv) report training movie names and weights. A repeated test movie in that file represents a different training set.

[Code](../src/space_temp/night_sources.py) · [Tests](../tests/test_night_sources.py) · [Decision](../results/night/sources/decision.csv) · [Summary](../results/night/sources/summary.csv) · [Dates](../results/night/sources/dates.csv) · [Movies](../results/night/sources/movies.csv)
