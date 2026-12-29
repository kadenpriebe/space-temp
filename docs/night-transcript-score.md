# Did a live signaling movie predict RNA in the same cell?

**Only weakly.** At 150 minutes the movie scored 0.095 on 100 selected genes. A single number, the current level calibrated using the observed history, scored 0.092. The movie improved the forecast in only one of four technical groups. The [three required conditions](night-transcript-plan.md) were a score of 0.10, an improvement of 0.030 and at least three group wins. It missed all three.

The [training run](night-transcript.md) selected genes using 197 development cells. We [published forecast fingerprints](https://github.com/kadenpriebe/space-temp/commit/636ff845fe299d464d25d92990b588f73381bb74) for 8,114 genes in each evaluation group. The scorer regenerates every prediction and verifies the panels and fingerprints before loading the reserved RNA columns.

## What was predictable?

Each score is the average Spearman correlation between predicted and measured RNA across cells, calculated separately for each gene in each technical group. Each gene and group has equal weight. A score of one would mean perfect ranking of cells for every transcript with variation. Constant targets and predictions score zero.

| Input from the first 17 readings | Selected 100 | Frequent 100 | All 8,114 | Selected 100 at 300 minutes |
| --- | ---: | ---: | ---: | ---: |
| Current calibrated level | 0.092 | 0.021 | 0.014 | 0.038 |
| First and last | 0.078 | 0.016 | 0.011 | 0.022 |
| Five equally spaced | 0.087 | 0.022 | 0.013 | 0.101 |
| Summary statistics | 0.093 | 0.022 | 0.014 | 0.113 |
| Earlier readings sorted by level | 0.080 | 0.007 | 0.007 | 0.105 |
| **All readings in order** | **0.095** | **0.022** | **0.016** | **0.125** |
| Earlier readings reassigned among similar cells | 0.057 | 0.020 | 0.008 | 0.032 |

The first three columns use the same 171 cells at 150 minutes. The last column uses 68 other cells at a later endpoint, without retraining. All inputs share calibration from the full **visible** prefix. The latest value by itself would lack that calibration in a true single-image experiment.

## Where did the mean come from?

| Endpoint | ID prefix | Cells | Current | Ordered | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 150 minutes | 5 | 44 | 0.126 | 0.121 | −0.004 |
| 150 minutes | 6 | 63 | 0.042 | 0.101 | +0.059 |
| 150 minutes | 8 | 48 | 0.071 | 0.061 | −0.010 |
| 150 minutes | 10 | 16 | 0.130 | 0.096 | −0.034 |
| 300 minutes | 9 | 59 | 0.053 | 0.129 | +0.076 |
| 300 minutes | 10 | 9 | 0.023 | 0.121 | +0.098 |

The changes use unrounded values. Three of the selected genes had constant measurements in each prefix 10 group. Nine cells account for half of the secondary mean. The 300-minute signal merits a separate replication, especially because the two endpoints involve different cells and different mixes of technical groups. We cannot conclude that waiting longer helps.

Across the primary groups, Ordered gained 0.015 over Sorted and 0.002 over Summary. It beat reassignment in three groups. These differences also missed the stricter timing criteria. Gene selection made a large difference to the apparent signal. The all-gene correlation was only 0.016. A movie of one signaling protein offers little evidence here for broad RNA reconstruction.

## Reproduce

From the repository root after installation, keep the [published forecasts](../results/night/transcript/forecasts.csv) in place and run

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m space_temp.night_transcript_score
diff -r results/night/transcript-score runs/night/transcript-score
python -m unittest discover -s tests -p 'test_night_transcript*.py'
```

[Code](../src/space_temp/night_transcript_score.py) · [Tests](../tests/test_night_transcript_score.py) · [Group scores](../results/night/transcript-score/groups.csv) · [Panel averages](../results/night/transcript-score/scores.csv) · [Decision](../results/night/transcript-score/decision.csv)
