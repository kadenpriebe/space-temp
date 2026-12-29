# Can better placement help without buying a map of RNA?

The [distance study](night-distance-plan.md) varied how we chose protein sites. Even its coordinate-based plans still used RNA to predict the missing proteins. We will withhold RNA from both steps and test two questions separately.

1. Does planning for a known region still improve reconstruction?
2. How much does adding a full RNA map and the reference model improve the score at exactly the same protein sites?

## One budget in three datasets

Use the same seven sections and marker panels as the [budget experiment](night-budget.md). Score Sprox-seq tonsil, external tonsil and external lymph node separately. Draw 128 new regional masks per section with seeds starting at 381000007. Hide the quarter of spots nearest a random center. Allow 15 measurements per plan from the same 320 candidates outside the region, with five shared starts. Each site returns the whole protein panel. Fix every choice before revealing proteins. Score only the hidden region.

Keep the [variance reduction rule](night-budget-plan.md) and noise penalty of 0.25. General plans aim at all candidates. Targeted plans aim at the hidden region. Cross each with two selection rules and two predictors.

| Allowed information | Choose sites | Predict hidden proteins |
| --- | --- | --- |
| Positions | Use the original position kernel only. | Fit kernel ridge regression on ranks of the 15 measured sites using that position kernel. No RNA or other-donor fit. |
| RNA available | Use the original selection rule, equally mixed RNA and position in Sprox and RNA similarity on the external tissues. | Use the exact reference plus correction from the budget study for that assay. |

The position kernel is the existing Gaussian similarity with squared-distance scale 0.22 times the median squared distance among candidates. Both the position plan and position predictor must work with all RNA values and reference predictions absent.

## Decisions

Average held-region Spearman correlations equally over markers and masks, sections within donor and then donors, or equally over external sections. Report contrasts paired by mask and the number of positive masks. Require each primary effect separately to clear its margin on average and stay positive in both donors or both external sections.

| Question | Primary comparison | Margin |
| --- | --- | ---: |
| Placement without RNA | Targeted minus general using only positions in both steps | 0.002 |
| RNA at the same sites | RNA predictor minus position predictor on the targeted sites chosen by position alone | 0.010 |

The first margin follows the distance test. The second uses the earlier [sampling improvement goal](night-plan.md) as a practical scale for an additional map. These thresholds do not measure financial return.

## Controls

Repeat the comparison on the same position-selected sites with inverse squared distance weighting of the 15 measured ranks. Also predict with the assay's RNA-based kernel on just those ranks, omitting the reference. Report the RNA reference alone at zero sites. Compare the fully RNA-enabled pipeline to the position-only pipeline at 15 sites and break down the difference into prediction at fixed sites and changing placement with the RNA predictor fixed. No control can replace a primary score.

Replay the earlier masks from the distance study and verify scores for the RNA predictor under both selection rules. The new masks revisit familiar specimens. The RNA predictor has access to other-tissue training and a different reconstruction method. Its gain cannot isolate a molecular mechanism or establish that a platform is worth its cost.
