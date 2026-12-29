# Can five well-timed reporter measurements replace a dense history?

The [Teague horizon experiment](night-horizon.md) found a useful signal after 24 hours of observation. With roughly 18 hours left in the test movie, a model given all earlier SMAD4 readings predicted later descendant markers better than one given only the current image. Five evenly spaced visits trailed that dense model in the original comparison. This experiment asks how much of the gap remains when we optimize the visit times and keep the model settings fixed.

This is an exploratory reuse of familiar outcomes. We will publish this plan before schedule selection and freeze every prediction before scoring the second date. We will keep the [original cutoff, ancestry and outcome definitions](night-horizon-plan.md). The target for each eligible live cell is its registered descendants' mean within-field rank for ISL1, SOX2 and NANOG after fixation.

## What a visit buys

Ordinary tracking, including appearance and movement, remains available throughout the movie. A visit measures the SMAD4 reporter. One visit is always the current image, including nearby SMAD4. Earlier visits provide only the focal cell's ratio along its observed ancestry. Test total budgets of two through five visits. For example, a five-visit schedule at hour 24 can choose four earlier times from 0, 2, 4, …, 22 hours.

At each selected time fill missing readings with the median among eligible cells with an observed reading in that field. If an entire visit is absent, use zero. Do not use unselected times for this fill. Join the earlier visits with straight lines and hold their first and last values outside the sampled interval. Compute the mean and four successive quarter means of this estimate on the earlier ten-minute grid. Keep the current image separate. This gives the same five historical features as the dense Ordered model. We will also test the chosen readings directly without interpolation.

## Select on August 27, 2021 only

1. At hour 24 evaluate all 793 schedules of one through four earlier visits. Fit the [shared horizon setting](night-horizon.md) for everyone, the mixed kernel with penalty 0.001. Use within-field ranks of visible features, equal training-field weights and the same training targets as before.
2. Leave one of four training fields out at a time. Choose the schedule with the highest mean validation Spearman correlation, giving equal weight to each field and marker. Break exact ties by earlier times in lexicographic order. Select separately per budget. Record all validation scores. To check overfitting, hold out each training field in turn and repeat selection by rotating validation among the other three. Report the chosen times and the score on the excluded field.
3. Refit each selected schedule on all four fields. Freeze forecasts and row fingerprints for all six September 28, 2022 fields. The primary cutoff is **24 hours**. Transfer the same visit fractions to 12 and 18 hours for a longer forecast and 30 hours for a shorter one. Refit the model on the first date at each cutoff without changing the schedule fractions. No model selection uses the second date.

## Separate timing from other advantages

Use exactly the same eligible cells for all methods at a given cutoff. Compare with Tracking, Current, Five visits, Mean, Sorted, Ordered and Spatial from the horizon experiment. Include a Current control with five neutral columns to preserve input dimension. For each budget compare the same interpolation using equally spaced visits from start through cutoff. At five visits also report the distribution across 32 schedules sampled uniformly without replacement from all 495, using NumPy's default generator with seed 24813. No alternative schedule can replace the primary choice.

- **Timing and identity.** For five visits shift all four earlier visits by 30 minutes in either direction, clipping to the earlier grid. Separately replace earlier summaries with another starting family's summaries matched on current SMAD4, H2B and division count as in the horizon experiment.
- **Settings.** Report each of the 14 common kernel and penalty choices at hour 24 and the prior per-arm horizon settings for the original baselines. No retrospective winner selection.
- **Missing readings.** Count missing visits. Repeat scoring on cells observed at every time needed by all four selected schedules and their evenly spaced controls. The original eligibility filter itself checks unscheduled SMAD4 availability. At hour 24 rerun the five-visit comparison with a second roster based on the same coverage rules applied to observed tracking nodes, a finite current reporter and no requirement on earlier reporter availability. Refit under these rules with the schedule fixed. Check that removing all unselected earlier reporter measurements cannot change this sparse input.
- **Related cells and tracking loss.** Repeat the original family, fixed-family and consecutive-follow-up checks. The fixed families are determined from all seven original cutoffs. Report losses. A field with fewer than five scored units or a constant target makes that comparison inconclusive.

## What would count as recovery?

Score each marker within field, average fields within wells, then wells and markers equally. For a constant prediction use zero correlation. **The five-visit model at 24 hours is primary.** Require a score of at least 0.30, a gain of at least 0.030 over both Tracking and Current, a gain against both in each well and at least two markers, and a score no more than 0.020 below dense Ordered. Also require recovery of at least 75% of Ordered's positive gain over Current. If Ordered gains less than 0.030, treat recovery as inconclusive.

A distinct claim that optimizing times helped requires a gain over the equally spaced schedule with the same representation of at least 0.020 overall and positive gains in both wells. Report both rules for every budget and cutoff. To call recovery robust require a positive five-visit gain over Current at 24 hours in the tracking-defined roster, fixed families and at least 10 of 14 shared settings. Two wells on one known test date cannot establish generalization or a minimum instrument cadence.
