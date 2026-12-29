# Does a cell’s history help because it averages away noise?

**The average of four earlier readings helped on all 11 test dates. Their exact order added little.** At a four-frame lead, adding just the earlier mean to a learned brightness snapshot cut error by **7.11%**. A simple weighted average captured most of that gain.

This is an exploratory follow-up on the [already scored EPIC pha-4 recordings](night-pha4-score.md). The earlier locked test missed its target. Its history model kept the first earlier reading separate and included 3D context. Here the main comparison drops both cell identity and spatial coordinates, treats all four earlier values symmetrically and holds the model settings fixed. No EPIC outcomes enter training or penalty selection. We use a 5% reduction and wins on at least 9 of 11 dates as an exploratory benchmark. Reusing these recordings limits how strongly we can generalize.

## What did each model get?

The target is a cell’s signed fluorescence reading four frames later. Error is mean absolute error in units of the recording’s interquartile range at the cutoff. Lower is better. A snapshot includes current brightness and rank within the current field.

| Forecast | Error | What the model can use |
| --- | ---: | --- |
| Carry forward | 0.57568 | The latest reading |
| Learned snapshot | 0.53709 | Brightness, rank and nonlinear transforms |
| Equal average | 0.51458 | All five readings weighted equally |
| Weighted average | 0.50941 | 40.8% current and 59.2% earlier mean, learned on training data |
| **Pooled** | **0.49890** | Snapshot plus the earlier mean and its difference from current |
| Sorted | 0.50844 | Pooled inputs plus all four earlier deviations from their mean, smallest first |
| Ordered | 0.51928 | Same inputs as sorted, with the four deviations in time order |

**How much can simple smoothing explain?** The weighted average must stay between the latest reading and the mean of the earlier four. It captured 86% of the pooled model’s improvement over carrying forward and 72% of its improvement over the learned snapshot. The pooled model beat this weighted average by 2.06%, winning 7 of 11 dates. Both are compatible with reducing measurement noise. Slowly varying biology, correlated errors and reporter kinetics can give a similar pattern. The data lack an independent measurement of the underlying state.

**Did the earlier readings have to belong to that cell?** Swapping histories between similarly bright cells in the same broad lineage raised pooled error to 0.52063, worse on 9 dates. Using a similarly bright cell’s history still beat the learned snapshot. Some predictive information survives the swap, so the full gain cannot be attributed to cell identity alone.

**Does chronology add value?** Ordered inputs beat sorted inputs on only 2 dates and increased average error by 2.13%. Reordering all four earlier values at test time raised the ordered model’s error slightly, from 0.51928 to 0.52309. We averaged the errors over all 23 alternative permutations. The model uses order, yet it did worse than a model that only knows the earlier mean.

## Does the answer depend on space or the forecast horizon?

| Inputs held constant | Snapshot | Pooled | Reduction | Dates won |
| --- | ---: | ---: | ---: | ---: |
| Brightness and rank | 0.53709 | 0.49890 | 7.11% | 11/11 |
| Also identity and lineage | 0.53735 | 0.49754 | 7.41% | 11/11 |
| Also current location and 3D neighbors | 0.55741 | 0.50751 | 8.95% | 11/11 |

Identity added little to the pooled model. Adding 3D context increased its error. The larger percentage in the last row reflects a weaker snapshot.

| Lead in frames | Training cells | Test cells | Pooled gain over snapshot | Gain on the same 1,445 test cells | Ordered gain over sorted |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,458 | 2,166 | 8.39% | 8.50% | 0.78% |
| 4 | 1,280 | 1,918 | 7.11% | 7.98% | −2.13% |
| 8 | 988 | 1,445 | 4.51% | 4.51% | 0.56% |

The second table uses brightness and rank. Each lead has a separate training cohort and fit. The common test cohort retains the same names at every lead. Exact elapsed times can differ across recordings.

- **Reporter groups.** At four frames the pooled model improved on the learned brightness snapshot by 8.24% across eight promoter dates and 4.02% across three protein-fusion dates.
- **Influential recordings.** Omitting one acquisition date at a time left 5.98% to 7.63% improvement overall.
- **Incomplete tracks.** Of 2,208 forecasts, 290 lost continuous identity by frame four. For a missing reading the difference in absolute errors cannot exceed the distance between predictions. Under hypothetical completion the gain over the snapshot ranges from +0.01385 to +0.05301 in cutoff spread units. The eight-frame range crosses zero. These bounds describe missing data, without estimating statistical uncertainty.

## Further checks after seeing the main comparison

At four frames, restricting pooled forecasts to stay between current and earlier mean altered 43.4% of predictions under date-balanced weighting. Error fell slightly to 0.49596. This restriction beat the original pooled model on only five dates and hurt at eight frames. Copying the current signal into all earlier slots and retraining produced 0.53557. Swapping histories both in training and testing produced 0.52140.

As a second direct test of timing, we tried the same 10,626 weighted averages on the training recordings with earlier readings arranged either by magnitude or by time. Weights were nonnegative, summed to one and varied in steps of 0.05. Magnitude order scored 0.50495 at four frames versus 0.51297 for time order. [Weights](../results/night/smooth/filters.csv) list the four earlier positions from smallest to largest or oldest to newest.

**Implication for Space-Temp.** This endpoint supports testing repeated readings as a way to stabilize a noisy signal. It gives little evidence for the added value of fine spatial detail or the exact order of past measurements. The study cannot determine the right sampling interval.

## Reproduce

Use the [same archive, series and cutoff](night-pha4.md) and the [original mixed kernel](night-worm-history.md#implementation-and-reproduction) to predict normalized change. Every comparison gives dates equal weight, then recordings within date, then cells within recording. The main fit uses the original penalty 0.01. A second fit selects one of the same eight penalties per arm by leaving each of five training dates out in turn. It picked 0.01 for all four brightness models at the primary lead. The single averaging weight separately minimizes training absolute error by weighted median.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_smooth
diff -r results/night/smooth runs/night/smooth
```

[Summary](../results/night/smooth/summary.csv) · [Dates](../results/night/smooth/dates.csv) · [Series](../results/night/smooth/movies.csv) · [Training choices](../results/night/smooth/selection.csv) · [Additional checks](../results/night/smooth/checks.csv) · [Code](../src/space_temp/night_smooth.py) · [Tests](../tests/test_night_smooth.py)
