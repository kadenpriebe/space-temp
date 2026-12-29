# Does it matter whose earlier SMAD4 measurements we use?

At hour 24, a cell’s earlier reporter signal helped rank the later protein measurements of its descendants in [two test wells](night-visit.md). Nearby cells can share their environment. Would another cell’s earlier signal work just as well if it lived nearby, looked similar and had similar signaling now?

This is an exploratory replay of previously scored outcomes. We checked how close the matches could be from cutoff inputs before writing this plan. We will freeze the assignments and forecasts before scoring these comparisons.

## Hold the forecasts fixed

Use the [same eligibility rules and targets](night-horizon-plan.md) and the [same shared model](night-visit-plan.md) with the mixed kernel and penalty 0.001. Train only on the 2021 date. Verify the earlier forecast fingerprints for Tracking, Current, dense Ordered, the selected five visits at hours 2, 14, 16, 20 and 24, and the original five-visit reassignment. Keep all 288 eligible cells in the 2022 recording at prediction time.

**Dense Ordered is primary.** The selected five visits give a second comparison. In both, replace only the five features summarizing earlier SMAD4 at prediction time. Preserve the recipient's entire ordinary tracking record, its current SMAD4 and the current neighborhood. The donor keeps its own current measurements too. No earlier SMAD4 values, future links or protein labels enter the choice of donor.

## Choose donors within a field

Use every eligible cell as a donor exactly once. Never borrow from the same starting family. Solve a minimum-cost assignment within each field. Assignments can form cycles of more than two cells.

| Assignment | Cost to minimize |
| --- | --- |
| Original | Sum of squared rank gaps for current SMAD4, H2B and observed division count |
| **Local match** | Squared distance in the image, squared current SMAD4 rank gap, mean squared gap across 20 tracking features, plus a quarter of the mean squared gap across current neighborhood features |
| Random | Independent uniform random costs for each assignment, repeated 99 times with NumPy's default generator seeded at 24199 |

Divide image distance by the diagonal of the bounding box of all visible nuclei in that frame. Use the model's field ranks for everything else. The 20 tracking features exclude the two position coordinates. Current neighborhood features are nearby SMAD4 mean, spread and contrast with the current cell. Use the same donors for both models.

Report achieved gaps for each assignment and field, including the fraction with a distance at most 0.25 of the diagonal, a current signal rank gap at most 0.15 and a tracking root mean squared rank gap at most 0.35. Only four cells in one field met all three in the cutoff check. For a closer comparison keep the lowest-cost half of each field, rounding up and breaking ties by recipient cell ID, without rematching. This allows some imperfect matches. Report coverage and balance again for scored cells.

## Decide what the comparison supports

Score the original mean ranks of registered descendants' ISL1, SOX2 and NANOG by Spearman correlation within field and marker, weighting fields within wells, wells and markers equally. Report the 99 random scores as a distribution. These draws describe how much unrelated substitutions disrupt the predictions. Keep any comparison with fewer than five units in a field or a constant target inconclusive.

For a signal specific to the recipient require a gain over Current of at least 0.030 and over the local match of at least 0.020, with each gain positive in both wells and on at least two markers. Report each model separately. To call it robust also require positive gains over both alternatives when weighting starting families equally, among the closer half, and on uninterrupted descendant paths. Report the uninterrupted group with its original targets as a separate check, plus scores omitting one field at a time.

This swap can disrupt relationships between inputs even when matching works well. It tests the trained model’s reliance on the link between cell and history. It cannot identify a causal role of SMAD4 or rule out measurement and tracking artifacts.
