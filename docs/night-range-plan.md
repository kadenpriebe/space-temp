# What happens if the graph can see farther and train longer?

All ten configurations selected inside the training donors in the [first graph experiment](night-graph.md) used the broadest candidate neighborhoods and the final training checkpoint. This is a reason to extend the search. It does not tell us that longer training generalizes.

## Fixed extension

Keep the identical 22 RNA inputs, normalization, eight targets, source validation blocks, two donor folds, scoring and [success threshold](night-plan.md). No additional measurements or labels. Keep the architecture, optimizer, dropout 0.10 and the same three seeds throughout. Dropout 0.10 occurred in eight of the ten training selections. The original donors have already informed model design.

Test ranks alone or ranks plus scaled logs, one or two rounds of aggregation, and both the rank regression and correlation losses. Cross these choices with two ranges.

| Range | Close group | Broad group |
| --- | --- | --- |
| Previous long range | Up to 16 neighbors, width 1.35 | Up to 60, width 3.10 |
| New long range | Up to 32 neighbors, width 2.00 | Up to 160, width 5.50 |

Widths are in median nearest-neighbor distances. The center spot is excluded. Distance ties keep the same tree lookup as before for the previous arm. Checkpoints are 80, 140, 220, 400, 700 and 1,100 steps. Use only source validation to choose five distinct configurations with their strongest checkpoints, averaging ranks over seeds and then over configurations. **That graph ensemble is the only primary forecast.** Count it as a success only for overall median Spearman at least 0.72107289 and a gain in both donor medians.

## Can we attribute any gain?

Recompute the selection four ways with the same candidate grid. Restrict to the previous range or permit both ranges. Stop at 220 or permit all checkpoints. For each selection, refit exactly the five chosen settings and average their ranks. Reuse the same weights for any shared model and checkpoint. This separates a wider search from extra training and from changing the search set in other ways. Verify the overlapping source results against the first experiment. Save all choices including any that stopped early.

Also report the original spatial baseline, a half-and-half blend with the primary ensemble, within-tile variation, and individual marker performance. No ablation or alternate blend can replace the primary score. This is a development test on familiar tissue.
