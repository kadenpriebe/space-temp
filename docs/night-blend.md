# How much should we trust a different lab for each protein?

In the [first cross-assay replay](night-bridge.md), adding a full correction helped some markers but hurt CD3 and CD8. At 30 or more sites, the model trained only on the new section overtook the corrected reference on both tonsil tests. This follow-up asks whether a small number of measurements can tell us which predictions to trust.

## What happened at 15 sites?

**Combining the two predictions helped on tonsils. Learning separate weights for seven proteins did not beat a simple average.** The learned blend passed its overall test. Its gain over the zero-site reference exceeded 0.020 for both kinds of hidden locations in both sets of masks. Every section improved. The gain over the original full correction ranged from 0.02135 to 0.02296.

The table gives mean rank correlations. Each method after the first row has access to the same 15 sites per section. Scattered spots and a contiguous hidden region are separate tests.

| Tonsil method | Original scattered | Original region | Fresh scattered | Fresh region |
| --- | ---: | ---: | ---: | ---: |
| Other lab alone, zero sites | 0.42201 | 0.40756 | 0.42301 | 0.40828 |
| Local fit, 15 sites alone | 0.45275 | 0.41139 | 0.45682 | 0.40237 |
| Original quarter correction | 0.43347 | 0.41721 | 0.43473 | 0.41767 |
| Original full correction | 0.45475 | 0.42614 | 0.45655 | 0.42391 |
| One shared learned weight | 0.47360 | 0.44943 | 0.47661 | 0.44564 |
| Learned weight per protein | 0.47613 | 0.44910 | 0.47858 | 0.44526 |
| Misassigned protein weights | 0.46841 | 0.44471 | 0.47115 | 0.44116 |
| **Equal average** | **0.47649** | **0.45137** | **0.47987** | **0.44660** |

At 15 sites the budget-only rule also assigns 50% to each model. The equal blend scored 0.00035 to 0.00228 higher than the marker-specific method across all four comparisons. That fails the second test. The margins are small and cannot establish that equal weights are universally optimal. The practical next comparison is a preplanned batch with a simple average on new tissues.

### Does that hold at other budgets?

On fresh tonsil masks, learning weights at just five sites did worse than using the reference alone. By 120 sites it beat the sites-only model on both tests, though a simple weight based on the budget was still competitive. These are secondary analyses.

| Coverage sites | Scattered, local fit | Scattered, budget only | Scattered, learned | Region, local fit | Region, budget only | Region, learned |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0.28670 | 0.43506 | 0.42062 | 0.24206 | 0.41568 | 0.39220 |
| 15 | 0.45682 | 0.47987 | 0.47858 | 0.40237 | 0.44660 | 0.44526 |
| 30 | 0.50316 | 0.51446 | 0.50957 | 0.45125 | 0.47438 | 0.47259 |
| 60 | 0.53143 | 0.54003 | 0.53544 | 0.48060 | 0.49548 | 0.49701 |
| 120 | 0.55608 | 0.56191 | 0.55917 | 0.49877 | 0.50800 | 0.51431 |

### What changed across markers and tissues?

Averaging the two mask sets, the largest improvement was for CD20. At 15 sites the learned blend raised the scattered score from 0.19192 to 0.35871 and the hidden-region score from 0.18892 to 0.32156. Local RNA alone had already been informative for this protein in the [direct transcript check](night-paired.md). A gain over the transferred predictor does not establish that the new readings are the best possible source of information. CD8 dropped slightly on both tests.

The result also varied by tissue. On the fresh lymph node masks, the blend raised the scattered score from 0.26342 to 0.27217 but reduced the regional score from 0.22894 to 0.22292. That reversal limits the case for using this rule outside tonsils.

## Decision rule written before evaluating this blend

Keep the original 15-site test and the exact same preplanned coverage strategy. The primary predictor mixes the frozen reference and the model fitted on those sites, with a separate weight learned for each protein. Test the 128 previous masks and 128 fresh masks per section and test type, using consecutive seeds from 20261229 and 41210001 respectively. Both sets reuse the same four sections and the same previously inspected targets. New masks test sensitivity to site placement rather than biological generalization.

Require at least **+0.020 mean rank correlation over the zero-site reference** on both scattered and hidden-region tonsil tests, a positive gain within each tonsil section, and a positive average gain over the original full correction in each test. Require all these checks on both sets of masks. A success would apply only to this follow-up. The earlier method’s result stays unchanged.

Check a second, stricter claim separately. To argue that marker-specific calibration itself helped, the 15-site predictor must beat an equal blend, a budget-only rule, a single shared learned weight and the average of six deliberately misassigned weight vectors on both tonsil tests in both mask sets. Small positive differences are descriptive. These rules have no established practical or economic significance.

## How to learn a weight without looking at hidden targets

Every method sees the same RNA map and uses the [paired study reference](night-paired.md). It receives the same 5, 15, 30, 60 or 120 protein panels per section. All spots for a plan are chosen before any of its protein readings are revealed. Apply the following procedure separately at each budget.

1. **Set a starting weight.** With *n* purchased sites give the reference weight 15 / (15 + *n*). This heuristic gives the reference half the weight at 15 sites, where the earlier comparison suggested the two approaches were competitive.
2. **Hide some purchased sites.** Randomly partition only those *n* sites. Use two folds at 5 sites, three at 15 and five at larger budgets. Repeat with five deterministic partitions. For each fold refit the local kernel regression using ranks computed on the other folds alone. The reference is already frozen.
3. **Check the hidden portion of the purchased sites.** Rank the reference predictions, local predictions and observed signals separately within the validation fold for each marker. Center each rank column and divide by its root mean square. Constant columns become zero. For each marker choose a weight from zero to one that minimizes squared error of the blend plus eight times the squared difference from the starting weight. Sum errors over held-out sites and average over the five repetitions. This keeps a tiny validation set from dominating the decision.
4. **Refit and score.** Train the local predictor again on all purchased sites. Combine the centered, standardized ranks of the two sets of predictions across the scoring sites using the chosen weights. This last step sees their RNA and predictions only. Read the hidden protein values after predictions have been made for all budgets.

Use the same steps for a shared learned weight, averaging validation losses across proteins before adding the same penalty. The misassignment control rotates the seven fitted weights by one through six positions, leaving every protein prediction and observation in its original column. Score each rotation before averaging. Also report the fixed 50/50 blend and the starting weight without calibration.

## Limits

Score each marker by Spearman correlation on the same hidden spots and average equally over proteins, repetitions and sections within each tissue. As in the [original replay](night-bridge.md), the source assays differ, test values are processed and the entire RNA map is available. Choosing a weight after collecting a batch does not require feedback during acquisition. The same two tonsil sections informed this method’s design. The two sequential lymph node sections are a separate tissue comparison.

## Reproduce

Use the [paired input setup](night-paired.md#reproduce), then run the command below. The 2,048 replays cover four sections, two mask types, two seed sets and 128 repetitions each. Each replay reuses the same preplanned locations across methods and the nested budgets.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_blend --data data --out runs/night/blend
```

[Code](../src/space_temp/night_blend.py) · [Scores](../results/night/blend/summary.csv) · [Sections](../results/night/blend/sections.csv) · [Markers](../results/night/blend/targets.csv) · [Reference weights](../results/night/blend/weights.csv) · [Paired comparisons](../results/night/blend/paired.csv)
