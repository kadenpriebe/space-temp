# Can a learned forecast make better use of a cell’s past?

Averaging two readings [missed the original embryo target](night-worm-score.md). A rising reporter might call for extrapolation, while a noisy reporter might call for smoothing. We tested whether learning a correction to the current reading helps on a different acquisition date.

**History lowered error on all five held-out dates.** The gain was 6.65% against the snapshot selected inside training. A particularly strong snapshot with matched settings narrowed the gain to **2.73%**. The best history model used summaries of the middle three frames and could ignore their order. Repeated readings might simply stabilize a noisy measurement.

## What changed?

| Inputs | Date-balanced error |
| --- | ---: |
| Repeat the latest reading | 0.77017 |
| Average just the first and current readings | 0.77703 |
| Learn a correction from current brightness | 0.74898 |
| Add lineage and cell identity | 0.71094 |
| Add 3D context to brightness alone | 0.73513 |
| Use brightness, identity and context together | 0.72931 |
| Also give the first reading | 0.71037 |
| Also give summaries of the middle three frames | **0.68415** |
| Also describe the order of the middle frames | 0.68721 |

Each fitted row selects settings within its own feature family. The primary comparison below also picks the family in training. Lower mean absolute error is better. Units are the spread between the 25th and 75th percentiles in the cutoff frame.

| Held-out date | Carry forward | Selected snapshot | Selected history | Matched identity control |
| --- | ---: | ---: | ---: | ---: |
| 2024-10-09 | 0.76397 | 0.66799 | **0.65892** | 0.66799 |
| 2024-10-10 | 0.79450 | 0.75185 | **0.72390** | 0.75185 |
| 2024-11-07 | 0.64931 | 0.59466 | **0.57905** | 0.59466 |
| 2024-11-08 | 0.83187 | 0.88353 | **0.76511** | 0.77360 |
| 2025-04-19 | 0.81123 | 0.76661 | **0.69379** | 0.72854 |
| Mean | 0.77017 | 0.73293 | **0.68415** | 0.70333 |

The selected history beat carrying forward by 11.17%. It beat the selected snapshot on eight of nine embryos. All five training splits chose the same unordered summary model, even when allowed to fall back to a simpler snapshot. The primary exploratory rule passed. A small number of dates and reuse of the original recordings limit the evidence.

## How strong is the case for more readings?

- **Pairing.** Swapping earlier histories between similarly bright cells within the same broad lineage and embryo raised the history model’s error to 0.72962. The earlier readings contain information about the particular cell.
- **Ordering.** The separate order-sensitive model scored 0.68721. Rearranging the middle frames raised its error to 0.69399. The model allowed to ignore that order still did better.
- **Choice of comparator.** On November 8 the snapshot selected on the other dates did unusually poorly. Dropping just this date from the final average reduces the relative gain to 4.51%. In a post hoc control, we gave the snapshot the same kernel type, response transform and penalty as the model with unordered summaries. Current brightness and identity then scored 0.70333. Including 3D context as well scored 0.71086. The gain over each is below 5%.
- **Loss of tracks.** The same 233 cells as in the first experiment lack a continuous identity through the target. Under the [hypothetical missing-outcome calculation](night-worm-score.md), the gain over the selected snapshot ranges from +0.00495 to +0.07428. Against the matched identity control it ranges from −0.01572 to +0.04814. These are bounds under hypothetical completion, not confidence intervals.

## Plan fixed before fitting this follow-up

**Exploratory test.** Keep the [same nine embryos](night-worm.md), five dates, cutoff near minute 150, four-frame lead, 1,513 forecastable cells and 1,280 observed outcomes. The earlier analysis made these recordings familiar. Retain its result separately. No new recording has been added.

1. Exclude one entire date from fitting and selection. Within the remaining four dates, validate on each in turn. Give each date equal weight, each embryo within date equal weight and each scored cell within embryo equal weight. Use this weighting for training and for mean absolute error in units of the current embryo’s cutoff interquartile range.
2. Compare models of future change. Every fitted model sees the current reporter value normalized by the cutoff median and interquartile range, its rank and nonlinear transformations. Compare adding a lineage kernel, adding 3D location and current neighbor information, or adding both. The lineage kernel uses exact names and shared name prefixes. Matching names can occur on different dates because these worms have stereotyped lineages.
3. Give each temporal model all current features, lineage and space. Add the reading four frames earlier. A second version also uses the mean, spread and other order-independent summaries of the middle three readings. The full version also sees ordered changes over the five frames. No model sees later coordinates, future neighbors, track lengths or the held-out movie’s outcomes.
4. For each feature set compare linear kernels with an equal blend of linear and Gaussian similarities for the continuous features. Sum the active feature blocks with equal weight. Use ridge penalties 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1 and 0.3. Fit changes either on the normalized signal or its inverse hyperbolic sine. Convert forecasts back to the same scale before comparing them. Bound predicted changes to the training range in the fitted scale.
5. Select by lowest inner validation error alone. Keep one winner per feature set. The strongest selected snapshot can use any of the four current feature sets or one of the fixed current controls (carry forward, half toward the current median, half toward the four-neighbor mean). Select a history forecast from the three temporal sets or the fixed two-reading average. Also report the training-selected winner across both groups to allow a simpler fallback.

**Decision.** The history winner must beat the snapshot winner and carrying forward by at least 5% in the date-balanced mean and beat both on at least four of five dates. Individual feature sets and the fallback cannot replace the primary comparison.

**Challenges.** Keep the fitted models frozen. Swap entire earlier histories between pairs of similarly bright cells within each embryo and broad lineage. Group ABa, ABp, MS and remaining founder lineages separately. Sort by current signal then cell name and swap adjacent pairs, leaving an odd final cell alone. Form pairs on the full roster available at cutoff, including cells lost by the scoring time. Separately, keep the first and current readings fixed and average the held-out errors across the five nonidentity permutations of the middle frames. These are diagnostic substitutions. They cannot identify a causal effect of timing, and matching by current brightness is imperfect. Compare with the refitted unordered model too.


## Implementation and reproduction

The lineage kernel averages exact identity and the shared-prefix length divided by the geometric mean of the two name lengths. The spatial block uses standardized XYZ, distance from center, depth interactions, and signal and distance summaries over four and twelve neighbors. The temporal blocks encode the earlier endpoint, intermediate signal distribution and frame-to-frame changes. Feature scaling uses the training dates. Within-embryo context uses all eligible observations at the cutoff, before follow-up is known. The Gaussian kernel takes the exponential of minus half the mean squared standardized distance. The mixed kernel weights linear and Gaussian similarities equally. The inverse hyperbolic sine compresses extremes while accepting signed values.

The [later sensitivity table](../results/night/worm-history/sensitivity.csv) reports gains as comparator error minus history error. Its final two columns split the cells at the 75th percentile of current brightness in the full cutoff frame. These descriptive checks were added after the primary analysis. Average embryos within each date before averaging dates.

After [retrieving the nine films’ tracking tables](night-worm.md#reproduce), run the following from the repository root.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_worm_history --data data/worm --out runs/night/worm-history
```

[Code](../src/space_temp/night_worm_history.py) · [Tests](../tests/test_night_worm_history.py) · [Summary](../results/night/worm-history/summary.csv) · [Dates](../results/night/worm-history/dates.csv) · [Embryos](../results/night/worm-history/movies.csv) · [Training choices](../results/night/worm-history/selections.csv)

### Check on the swapped-history control

The audit found that the simple two-reading average had kept its original value when the starting readings were swapped. Recomputing that average after each swap raises its error from 0.77703 to 0.82680. Only the swap column for this control changed. All fitted forecasts, model choices and unmodified errors were unchanged.
