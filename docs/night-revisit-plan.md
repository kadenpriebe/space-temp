# If we can revisit only a quarter of the cells, which ones should we choose?

Suppose every nucleus has been measured at the start. There is enough time for one more molecular reading in only a quarter of them. We need to predict a later signal across the whole embryo. Could earlier experiments tell us which cells to measure again?

This is a second prospective replay on the [same 30 reserved reporters](night-catalog.md). The decisions below are fixed before opening any follow-up measurements for them. We do not treat the two replays as independent replications.

## The rules

1. **Start now.** Use each recording's first frame with at least 200 named nuclei. Include every nucleus present at that frame, even a new one without a five-frame history. Assume identities are known. Use the initial signal, its rank, standardized position, distance from the center, size, lineage group and local summaries from the [catalogue encoder](night-catalog.md). No earlier signals enter the predictive models.
2. **Choose before looking.** Rank all the starting nuclei for a second reading two frames later. Attempt the first 25% rounded down. The list is fixed before looking at survival or additional brightness. If a selected nucleus is no longer tracked, its slot is lost. A second measurement provides just that cell's brightness, with no access to neighbors' second readings or to the distribution at that time.
3. **Forecast.** Predict brightness four frames after the start. Use the snapshot predictor for unselected cells and the updated predictor for cells with a newly acquired reading. With no second measurement available, fall back to the snapshot. Allow no further changes after freezing each policy and its inputs. Compare policies on the same outcomes, including all scorable cells they did not select.
4. **Score.** Require the original name continuously through the target and a finite final reading. Normalize by the starting interquartile range. Average absolute errors over cells within each movie, movies within each gene and genes equally. Report attempts, unavailable readings, scored fractions and performance by gene. Any wholly unscorable held-out gene makes the main comparison inconclusive.

## A policy learned entirely from other reporters

Use the same 85 development genes and four validation folds with strain and date checks. Fit two small feedforward networks, one for forecasts using the initial reading and one for forecasts with a repeat. Each predicts a correction to the latest available raw signal in normalized units. Both get the initial features. The latter also sees the new compressed brightness and its difference from the initial compressed reading. Fit with smooth absolute loss, transition 0.1, 64 hidden units, 800 updates and three seeds. Average seed predictions.

For each validation movie, simulate the benefit of the extra reading for **every** cell. Subtract updated absolute error from initial absolute error, assigning zero change to unscorable cells or missing repeats. Divide by the movie's fraction of scorable cells. With all starting cells equally weighted, the mean then equals the improvement among scorable tracks. Use only out-of-fold benefits as regression targets. A movie with no outcomes trains neither model.

Train five 32-unit networks for 500 updates with squared loss to estimate this benefit from the initial features. Average their predictions to rank candidates. Give each gene equal weight, then each movie and each eligible cell within it. Refit the two forecasting models on all development recordings. No architecture, seed, stopping point or budget is chosen using held-out signals.

## Controls and decision

Record digests of the decisions, initial forecasts and all inputs to the update model before opening the later readings. Score a second time with deliberately misassigned repeat values within the chosen set, after keeping each missing measurement missing. This intervention uses the same number of readings. It asks whether retaining the identity of each reading matters.

| Comparison | What it tests |
| --- | --- |
| No repeats and all repeats | The value of having an observation closer to the target |
| Uniform random, same number of attempts | The expected score of an untargeted revisit, computed exactly by linearity of expectation |
| Brightest first | Whether a simple intensity rule suffices |
| Largest deviation from four nearby nuclei first | Whether local contrast suffices |
| Farthest-first coverage in standardized 3D space | Whether spatial coverage suffices |
| Learned priorities | Whether the expected benefit of a second reading transfers to a new reporter |

**Primary success requires all three.** At 25%, lower error by at least 1% of the no-repeat error beyond uniform random, beat random on at least 60% of genes and beat each of the three preplanned heuristics in the overall average. Report 5%, 10%, 50% and 100% budgets as diagnostics. Also report the fraction of the full-repeat benefit recovered, only when that benefit is positive.

A second reading also shortens the remaining forecast horizon. Better forecasts alone cannot establish molecular memory. This is a replay with idealized per-nucleus costs and retrospectively tracked identities. Reading every fourth nucleus in a real microscope could cost nearly as much as reading every nucleus.
