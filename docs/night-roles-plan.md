# Can the two ends of each probe pair teach a better predictor?

The [count split](night-split.md) found that two disjoint sets of protein counts often agree on local detail that an RNA model misses. Agreement weakened when we compared only the first probes in one half to the second in the other. Those roles might offer complementary examples of how RNA relates to protein measurements. They could also encode assay artifacts.

We will train a network to answer questions like “is this spot in the top quarter of CD20 readings?” for the combined count and for each probe role separately. **Only the combined prediction contributes to the main score.** The role-specific questions provide additional training signals. This is a development experiment on two familiar donors.

## Keep prediction inputs and scoring fixed

Use all 9,087 spots, the original 22 RNA proportions with the original denominator, relative distances and the eight [relative protein abundance estimates](night-margins.md). No extra genes, assay totals, protein observations or absolute coordinates enter a test prediction. Fit on A1 and B1 to predict D1, then fit on D1 to predict A1 and B1. Recompute the [original ensemble](search-links.md) and verify its three scores.

Follow the [fixed goal](night-plan.md). Score Spearman correlation per section and marker, average sections within donor, average donors per marker and take the median across markers. Require at least **0.72107289** and higher medians in both donors than the original ensemble. Report all markers, both donors, [broad and finer correlations](night-align.md) and within-tile agreement.

## Learn from the training donor

1. For each marker compute appearances per pair as first probe, second probe and their sum. The sum is the existing target. Rank spots within each training block separately for each quantity. Use the same approach to ties as the original predictor.
2. Encode each RNA by its rank and the log of one plus its ratio to the image mean. Average these features over the closest 160 other sites with Gaussian weights. Try widths of 0.7, 1.5 and 3, or 0.8, 2 and 5.5 in median nearest-neighbor spacings. Include the original spot separately. Try each design with and without an extra indicator of nonzero RNA per gene at all four scales. Standardize each column within its image.
3. Fit a shared network with two hidden layers of width 64, SiLU and 15% dropout. For every marker and probe role, including the combined target, predict the standardized rank and the probability of exceeding each of seven thresholds from 1/8 to 7/8 of the rank distribution. Give equal weight to mean squared rank error and mean binary cross entropy over thresholds. Give the combined task half the total weight and each single role a quarter. At prediction time average the within-image ranks of the combined rank estimate and of its mean threshold probability.
4. Use AdamW with learning rate 0.002 and weight decay 0.03. At each step draw 192 spots with replacement, giving every source block equal expected weight. Average predictions over seeds 417, 853 and 1193. Compare steps 100, 300, 700 and 1,400. Fit and select using only the training donor. Validate on one section at a time or, for D1, on one quadrant at a time. Split before computing any features or labels. Score each setting by median marker correlation after averaging blocks. Keep the best checkpoint per design, breaking ties toward fewer steps, then the top three of four designs, breaking ties in listed order with no indicators first within each width set.
5. Refit on the whole training donor and average the three selected predictions. **The sole primary model** equally blends its within-image ranks with the original ensemble's ranks. Report each constituent separately.

## Isolate the value of probe roles

Refit each control with the same selected designs, steps, seeds and final blend.

- **Copied labels.** Replace both role targets with the combined target. The network size stays the same.
- **Randomized orientation.** Group unscored probes into a ninth category as in the count split. For each pair of distinct categories, randomly redistribute which end came first across the training spots. Preserve the exact number of each unordered pair at each spot and the total number in each direction within the section. The eight combined targets cannot change. Use a fresh orientation for each network seed.
- **Rank loss alone.** Keep the two real role tasks but remove all threshold supervision and use only the rank estimates.

Require a gain of at least 0.005 in the overall median and positive gains in both donor medians against **each** of the first two controls to attribute an improvement to role labels. Apply the same rule separately to rank loss alone to support threshold supervision. To support improved fine detail over the original model, require at least 0.010 improvement in median finer correlation and positive finer gains in both donors. No comparison replaces the primary prediction.

## Can RNA predict which end ranks a spot higher?

As a separate diagnostic, use the difference between the two single-role predictions from the network alone. Rank each predicted role within the image before subtracting. Compare to the corresponding difference in measured role ranks, by Pearson correlation after removing the measured combined rank and the rank of total probe depth from both differences. Use these measured values only for scoring. Repeat with the randomized-orientation network. Require a median of at least 0.10 and a gain of at least 0.05 over randomized training in each donor. A positive result could reflect differences in probe chemistry or tissue composition. It would not establish that molecules bind or change over time.
