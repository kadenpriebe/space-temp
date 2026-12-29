# Would the schedule help if we switched dates?

[Five readings](night-burst.md) helped in two wells recorded in 2022. The schedule was selected using 2021. Applying that schedule to 2021 would mix tuning and evaluation. Instead use a **fixed six-hour interval** at 0, 6, 12, 18 and 24 hours. Compare with Current and with five images over the final 40 minutes. Use the four earlier values directly. Keep the shared model, original eligibility, training-field weights, within-field ranks, hour 24 decision and three slots per field. All schedules still need tracking.

## Two directions

Train on each recording date and predict the other, fitting from scratch. Test horizontal transfer across four fields from different conditions in 2021 and six fields from one condition in 2022. Give fields equal weight within each date. Each direction uses the other one's targets in training. Both dates have been studied. These are sensitivity checks, with no independent validation claim.

Freeze all predictions and family rankings in both directions before calculating the new comparisons. Check the earlier 2022 Current and Burst predictions and the published schedule at hours 2, 14, 16, 20 and 24. Exclude the selected schedule from any standalone evaluation on 2021.

## What would count?

- **Ranking.** Require the fixed evenly spaced schedule to gain at least 0.030 mean within-field Spearman versus both Current and Burst on each date, with a positive gain in a strict majority of fields against each. Score three stains equally. Require five scorable cells per field and a variable target. Use zero for constant predictions.
- **Decisions.** Require at least two extra ISL1 hits versus both Current and Burst on each date, with no loss in any field. Keep the [original family score](night-slots-plan.md) at 0.75 and count lost choices against the budget.
- **Sensitivity.** Repeat both comparisons under uninterrupted follow-up. Independently describe **all 495** choices of four earlier times on the two-hour grid between 0 and 22 hours, inclusive, feeding the model direct ranks. Report how often the gains survive across schedules and in both directions. Include every choice once without picking a winner. These schedules are highly correlated and do not create new samples.

The two dates differ in cell density, experimental conditions and recording setup. Failure could reflect those changes or fewer distinct training conditions. Success would justify testing a simple schedule on independent material.
