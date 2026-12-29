# When graph models disagree, should we trust them less?

**Disagreement identified hard spots but gave little guidance about which predictor to trust.** The combined model improved the original score from 0.70607 to 0.71185. An equal blend scored 0.71192. Both improved in both donors. Neither reached 0.72107.

## Two estimates of the same spot

On each human tonsil section we used 22 normalized RNA features to estimate the relative ordering of eight [protein signals](night-margins.md). Each model learned from the other donor. The [stack](night-stack.md) learns how to combine five predictors. The [graph model](night-range.md) averages five settings, each run with three initializations.

Under our [plan](night-consensus-plan.md), a graph prediction gets up to 75% of the vote when its five settings agree about a spot. Its weight drops toward 25% at the highest disagreement. Each marker and section has its own ranking of disagreement. The rest of the vote goes to the stack.

| Prediction | Overall | A+B held out | D held out | Within tiles |
| --- | ---: | ---: | ---: | ---: |
| Original reference | 0.70607 | 0.69675 | 0.73879 | 0.66063 |
| Graph | 0.70271 | 0.69762 | 0.74161 | 0.66502 |
| Stack | 0.70975 | 0.70938 | 0.73971 | 0.66759 |
| Equal blend | **0.71192** | 0.71021 | **0.74530** | **0.67263** |
| **Weight by agreement** | 0.71185 | **0.71166** | 0.74439 | 0.67214 |
| Reverse the weights | 0.71088 | 0.70764 | 0.74530 | 0.67149 |
| Shuffle the weights | 0.71148 | 0.70944 | 0.74509 | 0.67123 |

Overall means the median marker correlation after averaging sections within donor and donors within marker. The within-tile statistic subtracts the average rank of each small region before scoring. The rule needed a 0.002 gain over both equal and shuffled weights, and a gain in each donor over both. It failed that test.

## Why did disagreement fall short?

In the quarter of spots with the **least disagreement**, mean absolute rank errors were 0.125 for the graph and 0.122 for the stack. In the quarter with the **most disagreement**, they rose to 0.194 and 0.193. A reliable warning that both methods might struggle is different from evidence that the other one is better. These are two familiar donors from one study.

## What about exact ties?

Equal votes can differ in their last decimal places if averaged in floating point. We kept the [original graph result](../results/night/range/summary.csv) for verification. For the mixture we used integer rank sums, integer variance numerators and a common denominator for weights. Tied values then receive their average rank. The [earlier floating calculation](../results/night/consensus/summary.csv) gave 0.71185414 versus 0.71185340 with exact ties. Both decisions stayed the same. Reversing the training order reproduced all eight tables byte for byte.

## Reproduce

Use the [project setup](../README.md#run-the-experiments). This reuses the saved [training grid](../results/night/range/grid.csv), checks the selected configurations, refits both models and verifies their earlier scores.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m space_temp.night_consensus --data data --out runs/night/consensus
diff -r results/night/consensus runs/night/consensus
```

[Code](../src/space_temp/night_consensus.py) · [Tests](../tests/test_night_consensus.py) · [Decisions](../results/night/consensus/decision.csv) · [Quartile errors](../results/night/consensus/quartiles.csv) · [Donors](../results/night/consensus/donors.csv) · [Markers](../results/night/consensus/targets.csv) · [Detailed errors](../results/night/consensus/errors.csv)
