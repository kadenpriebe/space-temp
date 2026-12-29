# Do prediction errors tell us where to measure next?

**The feedback policy missed the 0.010 target.** It gained 0.00078 on scattered spots but lost 0.00055 in a hidden region, relative to preplanned RNA coverage with the same model. On 256 fresh masks, preplanning an equal mixture of three sampling rules matched feedback within 0.00006 on both tests.

A reference donor lets us estimate proteins from the new section’s RNA map before we measure any proteins. We used new measurements to correct errors. The [plan](night-policy-plan.md) specified three possible ways those errors could cluster, by position, RNA or predicted proteins. Feedback changed the weight given to each possibility as the results arrived.

## What helped at 15 sites per image?

Mean Spearman rank correlation on hidden sites. Each row includes the same five random starting sites and ten additional measurements, with a quarter-strength correction to the frozen reference.

| Selection and prediction | Original scattered | Original region | Fresh scattered | Fresh region |
| --- | ---: | ---: | ---: | ---: |
| RNA coverage, original predictor | 0.72811 | **0.72430** | 0.72751 | 0.71810 |
| RNA coverage, mixture predictor | 0.73130 | 0.72422 | 0.73050 | **0.71813** |
| Fixed mixture plan, mixture predictor | 0.73190 | 0.72386 | 0.73142 | 0.71783 |
| Feedback, mixture predictor | **0.73208** | 0.72368 | 0.73142 | 0.71777 |
| Shuffled feedback, mixture predictor | 0.73192 | 0.72362 | 0.73139 | 0.71779 |

**What changed when we let the model use the measurements?** Much of the small scattered-site gain already appeared with the mixture predictor and the original RNA plan. Scrambling errors at decision time barely changed the final score. This suggests that changing the prediction model explains more than learning where to look next. The shuffled rule kept the readings correctly paired when fitting the final predictor.

## Did more measurements help?

| Total sites | Feedback, fresh scattered | Feedback, fresh region |
| ---: | ---: | ---: |
| 5 | 0.72260 | 0.71450 |
| 10 | 0.72782 | 0.71644 |
| 15 | 0.73142 | 0.71777 |
| 30 | 0.73507 | 0.72018 |
| 60 | 0.73670 | 0.72201 |

These are learning curves for the same three sections from two donors. Additional masks change which sites are scored and can shift absolute numbers. Compare policies within a column. They do not establish transfer to new donors, equivalence between methods or savings on an instrument. The 10th and 90th percentiles in the paired file describe variation across masks, without estimating uncertainty about new patients.

## Reproduce

After the [standard setup](../README.md#run-the-experiments) run from the repository root. Use one worker to reduce memory use. The full run evaluates all four plans at six budgets on each of 1,728 image and mask combinations.

```sh
space-temp-fetch --data data
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_policy --data data --jobs 2 --out runs/night/policy
```

[Code](../src/space_temp/night_policy.py) · [Tests](../tests/test_night_policy.py) · [Results](../results/night/policy/summary.csv) · [Per donor](../results/night/policy/donors.csv) · [Paired differences](../results/night/policy/paired.csv)
