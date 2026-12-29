# Should we spend five readings on a short burst or a longer history?

The [reporter experiment](night-atlas-plan.md) tested whether earlier readings help. Here we keep the count fixed and change **when** the measurements occur. The four-frame outcomes of the 30 test genes have already been scored in the earlier project. This comparison is exploratory. We will separately lock forecasts for **eight frames ahead** before reading those outcomes for these genes.

## Fix the population and measurement budget

Use the same [EPIC roster](night-catalog.md), exposure exclusions, signal scaling and cutoff at 200 named nuclei. Train on the 85 development genes only. Require one continuous name from 16 frames before cutoff through the cutoff. A past-only screen found 24,889 eligible development tracks and 7,308 eligible test tracks. Use exactly this history requirement even in the snapshot arm. Unselected frames supply the tracking check only. Each selected frame gives the same per-nucleus features and neighborhood summaries as in the earlier study.

| Schedule | Frames before cutoff, including the current reading at 0 |
| --- | --- |
| Snapshot | 0 |
| Two readings | 0 and one of 1, 4, 8 or 16 |
| Five close, intermediate or wide | 0, 1, 2, 3, 4 or 0, 2, 4, 6, 8 or 0, 4, 8, 12, 16 |
| Five with the same endpoints as wide | 0, 1, 2, 3, 16 or 0, 13, 14, 15, 16 |
| All readings | Every frame from 0 through 16 |

## Lock and score

1. Use the [development winner](night-atlas-fit.md) for every schedule. The network takes the current features and their mean and standard deviation across the selected frames. It ignores the order of earlier readings. Refit separately per schedule and lead with the same 64 hidden units, smooth absolute loss at 0.1, 1,600 updates, gene-balanced sampling and three averaged seeds. No new selection. Include each schedule’s simple mean and carry-forward. For each five-reading schedule also fit the same ordered network twice, once chronologically and once with a fixed random permutation of its four earlier frames per recording. Keep the current reading last.
2. Forecast every history-eligible test track before checking who remains visible. Publish separate prediction fingerprints for leads four and eight. Reproduce both locks before scoring either. Compare the eight-frame model with applying the four-frame forecasts unchanged at eight. Also show four-frame errors on the common survivors to help detect changes in the scored population.
3. Require a continuous name through the scored lead and finite target. Report losses by recording, gene and lead and bounds on the close versus wide error difference for missing outcomes. Compute mean absolute error in cutoff interquartile ranges, averaging nuclei within movie, movies within gene, then genes equally. Omit empty movies from scores and count them. With any unscorable test gene, mark that lead inconclusive.

**Primary question.** Does the close schedule reduce mean error by at least 2% relative to wide, with lower error on at least 18 of 30 genes? Test this separately at four and eight frames with the directly trained models. Require both for a consistent close advantage. Report the reverse comparison at the same threshold as evidence against the hypothesis. No intermediate schedule or secondary control can replace either primary result.

**Timing check.** A useful order signal requires the chronological wide model to beat both its scrambled counterpart and its order-invariant counterpart by 2% with at least 18 gene wins each at both leads. Unequal spacing changes both recency and history length. The schedules with matched endpoints help separate these factors. Even a positive result could reflect reporter maturation, measurement noise or tracking. These are retrospective forecasts within one archive, with no claim of common frame duration or direct evidence of regulatory dynamics.
