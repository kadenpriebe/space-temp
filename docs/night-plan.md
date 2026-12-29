# Which claims will survive a harder test?

The [first search](search.md) established development scores on familiar samples. This document freezes the decisions for a second round. Its [starting point](https://github.com/kadenpriebe/space-temp/commit/9c0730ab3acb10817e49ce877919c4f3c4cc9ef2) includes all the original scores. The thresholds are research goals. They have no established clinical or economic meaning.

## Three development goals

| Task | Pass condition | What stays fixed |
| --- | --- | --- |
| RNA to protein estimates | Improve the median correlation of 0.70607289 by at least 0.015 and improve both donor medians | The 22 genes, normalization, eight protein estimates, donors, scoring and allowed inputs in the [original search](search-links.md) |
| Forecast reporter brightness | Reach mean absolute error at most 0.14148 by movie and at most 0.15135 by recording date | Same three movies and 56 tracks. Use data through hour 4 to forecast hour 8. The movie target is about 5% below 0.14893. |
| Feedback for sampling | Beat preplanned coverage by at least 0.010 mean rank correlation in each mask type, with the same predictor for both policies. Also beat the original reference plus coverage by that margin in each mask. | Same full RNA inputs, other-donor ensemble, 15 sites including five shared starting sites, candidate pools and donor-balanced [score](search-calibration.md) |

These are separate hypotheses. A positive result on any one is a reason to replicate that specific result. A change of inputs, a post hoc subgroup or the best row chosen from an outer test table cannot pass a goal. Use training-only selection or a rule written down before fitting. Preserve failed attempts. Test the strongest simple baseline and any conflicts between the primary and sensitivity analyses.

For feedback, start with the 32 existing masks and check the direction on fresh masks with independent seeds, clearly distinguishing additional location samples from additional donors. Test a mixture of spatial and RNA similarity models. The adaptive policy can change their relative weight using only readings from the purchased sites. Pair it with a fixed batch and the same predictor to separate gains from better reconstruction and gains from changing the plan.

## One test on additional recordings

Use the [Kok et al. tracking archive](https://zenodo.org/records/21320892). Reserve six previously unused Axin2 ablation movies and four with the additional condition in the archive. Do not use their later readings to choose methods. This is a shift of experimental conditions within the same study. We do not know that these represent independent donors.

**Primary question.** On these ten movies, does the average of the first and current reading improve the forecast relative to simply carrying the current reading forward? Compare their mean absolute errors at offset 40, after dividing all brightness values by the median at offset 20. Use offsets 0 and 20 for the two-reading average. Actual timestamps and intervals will be reported. Ignore all later information when forecasting.

Require valid intensity per positive volume at offsets 0, 10, 18, 19, 20 and 40, a positive cutoff median and a continuous unbranched track between offsets 0 and 40. Use the first tracked frame in each movie as the origin. Include any movie with at least one eligible track. Document losses. Average errors over tracks within a movie, then movies within an acquisition code, then codes equally. An acquisition code is the filename prefix before `xy`. Report both conditions separately. Call a benefit robust here only if average error falls by at least 5% and both conditions improve. Report any reversal even if another task succeeds.

Keep the constant prediction of one, averages at offsets 0/10/20 and 18/19/20, and frozen predictors trained on the original three movies as secondary comparisons. Never use them to replace the primary comparison. Keep nine WKS220 recordings separate pending confirmation that their reporter and tracking measurements are compatible. Those fields share a recording code. Additional analyses after viewing the targets count as exploratory.

## Evidence standard

Use aggregate results with a reproducible loader, record all policies and splits, and test that hidden outcomes cannot change predictions. A full track through the target is required for scoring, which can bias the sample toward cells that stay visible. Include coverage and failure counts. Distinguish a prediction on a fixed image from a future measurement in living tissue.
