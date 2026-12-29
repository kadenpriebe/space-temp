# Does the order of earlier readings matter?

Knowing which measurements came first helped. **Once the first and current frames were identified, knowing the trend through the 19 frames in between failed to reduce average forecast error.** That result held for reporter brightness, local spacing and both together. This comparison does not test whether those 19 readings can be skipped altogether. Their summary statistics remain available.

## What changed in the test?

Every model uses the same 21 frames from hour 0 through hour 4 to predict hour 8. We kept the [original 56 tracks, scaling and three movies](temporal.md). Spacing means the distance in 3D to the nearest other measured position in each frame. The neighbor can change over time.

1. **Keep hour 4 fixed.** Start with current brightness and spacing, the mean and standard deviation of each over the earlier 20 frames, and average imaging depth. Now add the first reading relative to the earlier mean and the linear trend over those 20 frames.
2. **Keep hours 0 and 4 fixed.** Give both models the first reading relative to the earlier mean for both signals. Test just the additional linear trend over the intervening 19 frames.

In each case, a matched control gets the same extra features after scrambling the free frames. We use one random permutation per movie, shared by every track and both signals. We shuffle both training and test recordings independently, standardize on the training split and refit from scratch. This preserves the collection of readings and their within-frame relationships. It changes their time order.

## What happened?

Mean absolute error on held-out movies, lower is better. The baseline uses the fixed frames and unordered summaries. The last column counts how often the scrambled model matched or beat the chronological model in 999 repetitions.

| Fixed frames | Time features added | Baseline | Chronological | Scrambled mean | Scrambled wins or ties |
| --- | --- | ---: | ---: | ---: | ---: |
| Hour 4 | Brightness | 0.17455 | 0.15800 | 0.17763 | 4 |
| Hour 4 | Spacing | 0.17455 | 0.17862 | 0.17835 | 579 |
| Hour 4 | Both | 0.17455 | 0.15947 | 0.18114 | 5 |
| Hours 0 and 4 | Brightness | 0.15704 | 0.15814 | 0.15820 | 518 |
| Hours 0 and 4 | Spacing | 0.15704 | 0.15871 | 0.15888 | 519 |
| Hours 0 and 4 | Both | 0.15704 | 0.15996 | 0.16012 | 507 |

Holding out whole recording dates also gave no average gain from ordering the middle frames. Adding both trends changed error from 0.15209 to 0.15747. There are only two recording dates.

The [previous search](search-time.md) found that reversing the spacing change at prediction time disrupted one model. That tells us the model uses that feature. Here the models can refit after scrambling, and spacing order alone shows no consistent benefit.

## Interpretation and reproducibility

All models use the same additive ridge correction to the average of current brightness and the earlier mean. Each training movie has equal total weight. We normalize weights to sum to one and use a fixed penalty of 0.5 including the intercept. We average errors equally over test movies. The scrambled and chronological fits have equal numbers of inputs. The baseline omits the extra time features.

These are exploratory controls on previously inspected movies. Scrambling disrupts natural autocorrelation and can erase imaging artifacts too. The counts describe this stress test and do not establish statistical significance or rule out more complex dynamics. A practical follow-up would compare sparse and dense recordings on fresh samples with the model fixed in advance.

From an [installed checkout](../README.md#run-the-experiments) run the following commands.

```sh
python -m space_temp.temporal.get_tracks --out data/tracks
python -m space_temp.order_control --data data/tracks --out runs/search/order
```

[Code and seed](../src/space_temp/order_control.py) · [Summary including date splits and shuffle quantiles](../results/search/order/summary.csv) · [Per-movie scores](../results/search/order/folds.csv)
