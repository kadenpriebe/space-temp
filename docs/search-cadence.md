# Do we need a reading every 12 minutes?

**Dense sampling gave no consistent reduction in forecast error.** The comparison uses the same 56 tracked positions in three organoid movies. Every model sees the same endpoints, hours 0 and 4, and predicts Axin2 reporter brightness at hour 8. The three schedules allow two frames, three frames including hour 2, or all 21 frames at 12-minute intervals.

The [order test](search-order.md) kept summary information from intermediate frames even when it scrambled their order. Here we discard the unavailable frames before computing **any** predictor. A two-frame forecast uses only brightness and geometry measured at hours 0 and 4.

## Matched tests

All models start with the average brightness at hours 0 and 4. They learn a correction by the same six fixed ridge fits used in the [original sweep](search-time.md). Each pair of columns below differs only in the schedule. No hyperparameters are selected in this comparison.

| Correction | Hold out | 2 frames | 3 frames | 21 frames |
| --- | --- | ---: | ---: | ---: |
| Matched summaries | Movie | 0.15169 | 0.15147 | 0.15240 |
| Matched summaries | Date | 0.14771 | 0.15000 | 0.15488 |
| Keep endpoint features and add intermediate summaries | Movie | 0.14712 | 0.14747 | 0.14998 |
| Keep endpoint features and add intermediate summaries | Date | 0.14419 | 0.15498 | 0.15853 |
| Change only the depth average | Movie | 0.14712 | 0.14621 | 0.14538 |
| Change only the depth average | Date | 0.14419 | 0.14459 | 0.14505 |

Scores are mean absolute errors with equal weight per movie. Lower is better. The date check excludes all movies sharing the test movie’s recording date. There are only two distinct dates.

- **Matched summaries** use five features at every cadence. These are mean brightness, mean imaging depth and mean spacing over the available frames, plus endpoint changes in brightness and spacing. Spacing is the 3D distance to the nearest other measured position at that time. The nearest position can change identity.
- **Incremental summaries** retain mean endpoint depth and change in spacing. For brightness, depth and spacing, add the difference between the mean of the interior frames and the two-endpoint average. With no interior frames these three terms are zero. This isolates the value of extra measurements without discarding the endpoint model.
- **Depth only** reproduces the existing geometry comparison. Keep the change in spacing and vary the frames contributing to mean depth. The small movie-level improvement with dense depth readings reversed in the date check.

Some individual movies benefited. For the incremental comparison, dense measurements improved two movies, but the remaining movie’s error increased from 0.11955 to 0.14064. The results do not establish an optimal sampling frequency.

## What this controls

The comparison preserves the [original target scaling and complete-track cohort](temporal.md). The same training and test tracks are used for each schedule. All coefficients and feature scaling are fitted on the training movies only. The original tracking and cohort assignment used the full recordings, including future track availability. This retrospective simulation assumes that track identities remain known when observations are hidden. A real sparse recording could make tracking harder. These movies already informed the model design and independent validation is still needed.

## Reproduce

From an [installed checkout](../README.md#run-the-experiments) run the following commands.

```sh
python -m space_temp.temporal.get_tracks --out data/tracks
python -m space_temp.cadence --data data/tracks --out runs/search/cadence
```

[Source](../src/space_temp/cadence.py) · [Scores by schedule](../results/search/cadence/summary.csv) · [Scores by movie](../results/search/cadence/folds.csv)
