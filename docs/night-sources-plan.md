# Would recordings from the same condition help?

A [geometry correction](night-curvature.md) improved forecasts in three original mouse organoid movies and failed on ten additional movies. Here we change the training recordings and hold the correction fixed. These recordings and scores are familiar. This is an exploratory comparison of training data, separate from the [original development targets](night-plan.md).

## Keep a recording date out

Use all ten ablation movies as test movies, one recording date at a time. Treat rnd423 and rnd432 as one session, giving seven dates across two conditions. Never use a training movie from the test date. Exclude WKS220. Use the same 153 eligible forecasts at hour 4 and 126 observed outcomes at hour 8. Training uses complete examples only.

The primary comparison uses exactly two training movies from different dates, one movie per date. For each test date, compare three sources.

- The same additional condition on other dates.
- The other additional condition.
- The original study group of three movies.

Evaluate every eligible date pair within a source and every choice of one movie from each date. Use the same [nine-kernel geometry correction](night-curvature-plan.md) without tuning. Average **errors**, first over movie choices for a given date pair, then equally over date pairs. This estimates the average performance of fitting on two movies. It does not combine the predictions of many models.

## Compare to a cheaper forecast

Average absolute errors over scored tracks within a test movie, over movies within a date, then equally over the seven test dates. Report each condition separately and count date wins. As a sensitivity check, weight by scored tracks. Report the result from one movie in the same condition, averaging within each training date before averaging dates. Also train on all available same-condition movies, all additional movies outside the test date, and all eligible originals plus additional movies outside that date. Check that training on all three originals reproduces each earlier result. Include a simpler correction using only the mean training error of the two-reading average, with equal movie weights.

A practical win for two matched movies requires at least 5% lower date-weighted error than **each** of the original pair, the other condition pair and the simple two-reading average. Require improvement against all three in both conditions and on at least four of seven dates individually. The last count requires beating all three on the same date. Separately test whether the second matched movie beats a single matched movie. Do not promote a different training group or model if the primary comparison fails.

The conditions differ in recording year. The number of complete tracks varies across training movies. A difference between the groups cannot isolate the effect of treatment or establish independence of donors. This comparison asks which public recordings helped on these movies.
