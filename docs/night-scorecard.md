# Did we hit the original targets?

**Zero of the three targets passed.** We evaluated 22 primary methods. The targets come from the [original plan](night-plan.md). Each row below uses a method designated before that experiment's final comparison. We show the closest result within each task for orientation. The data have been used repeatedly for development.

| Task | What would pass | Closest primary result | Verdict |
| --- | --- | --- | --- |
| [Estimate protein signals](night-consensus.md) | Median rank correlation at least 0.72107289. Both donors improve. | **0.71185** from 0.70607. Both donors improved. | Missed the total |
| [Forecast organoid brightness](night-curvature.md) | Error at most 0.14148 by movie and 0.15135 by date | **0.14289** by movie from 0.14893, **0.14404** by date | Missed by movie |
| [Choose protein sites using feedback](night-boundary.md) | At least +0.010 in both tests against both coverage comparisons | **+0.00196** scattered, **+0.00812** regional against the same predictor | Missed both |

## What the numbers mean

**Protein maps.** Predict eight estimates on a donor never used for that fit. The input is 22 RNA features normalized using total counts from the full transcriptome. The outcome is a [relative signal from paired probes](night-margins.md). Average correlations within donor, then across donors for each protein, then take the median over proteins. The 0.71192 equal blend is a control. A [larger gene panel](night-rna.md) changes the inputs. Neither can replace a primary method.

**Organoid movies.** At hour 4 predict hour 8 on the same 56 tracks with observable outcomes. Error is the mean absolute difference in units of the movie's hour 4 median. Movies receive equal weight even when all movies from a test date are excluded from training. The closest result reduced the original error by about 4%. On [ten more movies](night-curvature.md) it lost to a two-reading average, 0.21500 versus 0.18186.

**Feedback.** Buy 15 readings. Compare choosing sequentially with choosing a fixed spread of sites using the same predictor, then compare with the original predictor and fixed coverage. Test both scattered hidden spots and a hidden region. Both comparisons must clear the threshold for both mask types on the 32 original masks per section and improve on fresh masks. A [plan made for the region in advance](night-pairplan.md) recovered nearly all the improvement. New masks reuse the same tissue.

## Check all three goals without downloading research data

Run this command at the root of the experiment branch with Python 3.12. It uses only the standard library and published tables.

```sh
python src/space_temp/night_scorecard.py --out runs/night/scorecard
diff -r results/night/scorecard runs/night/scorecard
```

To train a model from the public data, follow the [single-study and full replay guide](night-benchmarks.md).

The reader checks reference values, compares movie summaries with fold results and checks donor averages and paired differences for feedback. It reads eight-decimal summaries. The original scripts train and score each model. This quick check cannot detect every change in the raw inputs or validate a new donor.

| Published rows | Candidate studies |
| --- | --- |
| [8 protein methods](../results/night/scorecard/protein.csv) | [RNA](night-rna.md), [gene pairs](night-balance.md), [alignment](night-align.md), [stack](night-stack.md), [probe roles](night-roles.md), [graph](night-graph.md), [longer training](night-range.md), [agreement](night-consensus.md) |
| [10 organoid methods](../results/night/scorecard/forecast.csv) | [Initial correction](night-time.md), [sequence](night-sequence.md), [neighboring frames](night-reliability.md), [curvature](night-curvature.md), [relative geometry](night-relative.md), [local practice](night-adapt.md), [within-movie differences](night-contrast.md), [robust loss](night-robust.md), [proportional correction](night-scale.md), [distance check](night-support.md) |
| [4 feedback methods](../results/night/scorecard/feedback.csv) | [Mixture](night-policy.md), [learned choice](night-learn.md), [boundary](night-boundary.md), [pairwise uncertainty](night-pairplan.md) |

[Scoring code](../src/space_temp/night_scorecard.py) · [Tests](../tests/test_night_scorecard.py)
