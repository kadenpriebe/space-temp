# Is measuring closer to a hidden region enough?

In the [budget study](night-budget-plan.md), planning for a specific region improved the score at 15 sites in all three datasets. Those plans also tended to measure closer to the region. We will keep the number of nearby measurements approximately the same and ask how much it matters **which** nearby spots we choose.

## What stays fixed

Use the same three Sprox sections, two separately assayed tonsil sections and two lymph node sections. Keep each assay's exact RNA map, protein targets, reference model and correction. Sprox uses a half-strength correction with equal weights for position and RNA similarity. The external sections use the equal blend of reference ranks and locally estimated ranks from the RNA kernel. Vary only the plan for choosing sites.

Use the same [regional masks](search-sampling.md), holding out a quarter of each section closest to a random center. Generate **128 new masks per section**, with seeds starting at 271000003. Include 320 candidates outside the region. Each plan shares the first five measurements and chooses ten more. Fix all choices before revealing any protein values. Score only the held region. Reproduce the previous two 15-site plans on the archived fresh regional masks as a check, separate from the new results.

## Compare six fixed plans and their matched controls

Use three selection kernels in each study. One uses physical position, one uses the [RNA profiles](night-budget-plan.md) and the third averages the two kernels equally. For each kernel compare general coverage **G**, which maximizes expected variance reduction over candidates, and targeted coverage **T**, which does so over the hidden region. Use the established noise penalty of 0.25. The original choice of selection kernel remains primary in each study, mixed on Sprox and RNA on the external sections.

For each plan, reorder the 315 remaining candidates randomly within groups. Replace each of its ten additional sites by its image under the same permutation, keeping all ten distinct and allowing a site to stay put. Average scores across four random permutations per mask. Use the same permutations for all plans within a mask.

| Grouping | What the replacement keeps |
| --- | --- |
| Distance, primary | Sort by distance to the nearest target spot and put nine consecutive candidates in each of 35 bins. |
| Narrow distance | Repeat with three candidates in each of 105 bins. This preserves distance more closely and leaves more sites unchanged. |
| RNA | Use 35 bins of nine, ordered by the average squared RNA kernel similarity to the target spots. |
| Joint | Split by distance into seven groups of 45, then split each group into five bins of nine by the same RNA score. |

Break ties in candidate order. Report the mean distance to the region in typical spot spacings, RNA score and overlap with the original ten choices. Matching is approximate. It preserves bin counts and can disrupt coverage of different parts of the region.

## What would count as an effect beyond distance?

On the new masks score mean Spearman correlation across markers, then masks and sections within donor, then donors equally. Use equal section weight for each external tissue. Keep the three datasets separate. Report paired contrasts and the number of masks with a positive difference.

Let **D(T)** and **D(G)** be the scores after distance matching each plan. Compare the original gain **T − G** with the matched gain **D(T) − D(G)**. The second comparison keeps the plans' distance distributions while removing other choices within each distance bin.

For each study require all three contrasts below to be at least 0.002 overall and positive in both donors or both external sections.

1. **T − G** reproduces the benefit of targeting at 15 sites.
2. **T − D(T)** tests whether the particular targeted sites beat distance-matched replacements.
3. **(T − G) − (D(T) − D(G))** checks whether that benefit exceeds the gain from keeping the general plan's particular sites as well.

The last comparison accounts for the possibility that replacements damage both plans equally. Repeat the comparisons with the other grouping rules and kernels as controls. These cannot replace the primary result. A miss leaves the explanation unresolved. A pass supports information beyond these distance bins and cannot identify a biological mechanism. These are fixed plans on familiar tissues. No new donors or time points enter this experiment.
