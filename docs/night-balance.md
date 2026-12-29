# Can one RNA signal put another in context?

**Explicit comparisons between genes missed the original goal.** The median rank correlation was 0.70053 against an earlier 0.70607. The new model improved the median on one donor and lost on the other. We needed at least 0.72107 overall and improvement on both.

An RNA signal twice its typical level may mean something different when a second signal is also high. We tested whether it helps to give a model these comparisons directly. The [protein measurements](night-margins.md) estimate a marker's relative abundance among probe counts, so a comparison might capture differences in the mix of cells at a spot. Each target is a relative signal in fixed tissue. This experiment cannot identify molecular binding or forecast a later measurement.

## All models saw the same 22 genes

We ranked the locations in each image from low to high for each protein estimate. Higher Spearman correlation means closer agreement with the measured ordering. We averaged image scores within each donor and donors within each protein, then took the median over eight proteins. The mean column averages the same eight scores. The last column compares local variation after removing the average ranks in small tiles.

| Model | Overall | Hold out A+B | Hold out D | Mean | Within tiles |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier ensemble | 0.70607 | 0.69675 | 0.73879 | 0.72004 | 0.66063 |
| Basic signals at four scales | 0.70555 | 0.71057 | 0.74306 | 0.71932 | 0.65082 |
| Single-gene curves | 0.70135 | 0.71052 | 0.73053 | 0.71831 | 0.65446 |
| **Gene pairs** | **0.70053** | **0.71316** | **0.73466** | **0.71647** | **0.65276** |
| Gene pairs with one shared selection | 0.70764 | 0.71155 | 0.73106 | 0.71752 | 0.65625 |
| Equal blend of gene pairs and earlier ensemble | 0.70632 | 0.71434 | 0.73913 | 0.72264 | 0.66192 |

Basic improved both donor medians yet had a slightly lower overall median. Different markers occupy the middle in each donor. The overall score combines donors for each protein before finding the middle two proteins.

## What changed by protein?

| Protein estimate | Earlier ensemble | Gene pairs | Change |
| --- | ---: | ---: | ---: |
| CD3 | 0.7864 | 0.8027 | +0.0164 |
| CD4 | 0.7182 | 0.7364 | +0.0182 |
| CD8 | 0.6762 | 0.6759 | -0.0003 |
| CD20 | 0.6876 | 0.6813 | -0.0063 |
| CD21 | 0.8056 | 0.7699 | -0.0357 |
| CD27 | 0.6948 | 0.6817 | -0.0132 |
| CD38 | 0.7173 | 0.7194 | +0.0021 |
| PD1 | 0.6741 | 0.6644 | -0.0097 |

The largest gain was CD4, driven by an increase of 0.0522 on A+B. In D the CD4 score fell by 0.0158. The largest loss was CD21, which dropped by 0.0658 on D. The models make different errors across the two donors. These results favor keeping the earlier ensemble as a reference.

## How we tested the idea

The [plan](https://github.com/kadenpriebe/space-temp/commit/7eacb26065d810459ecca645d9d4ff0d415951a9) preceded fitting this model. The three sections were used in earlier experiments, making this a development test.

1. Use the same 9,087 spots, the same 22 RNA fractions and the same eight targets as the [original benchmark](search-links.md). Use distances between spots. Hold out A1 and B1 together or D1 alone.
2. Standardize each gene relative to its mean after limiting extreme values. Use the local signal and three spatial averages. **Basic** includes ranks and log values at each scale, plus nearby averages of the original RNA ranks.
3. **Gene pairs** adds all 231 comparisons at each of the four scales. The formula $(a-b)/(a+b+c)$ produces a signed difference and damps the comparison when both signals are weak. **Single-gene curves** replaces the second signal with 11 fixed levels per gene. This gives a similar number of extra features using only one gene at a time.
4. Validate on whole training images or, for D1 alone, on four quadrants. Compute ranks and neighborhoods separately inside each block. Select from 192 settings each for Gene pairs and Single-gene curves and 32 for Basic. For each protein give its own validation correlation and the median over proteins equal weight. Average the predicted ranks from the five strongest distinct configurations per protein, or four for Basic.
5. Refit on the full training donor. For an additional control, select one set of configurations across proteins by median validation correlation alone. Also compare an equal average of the final Gene pairs and earlier ensemble ranks.

To claim that comparisons between genes helped, the primary model had to exceed both Basic and Single-gene curves by 0.005 overall and improve both donor medians against each. Its overall differences were -0.00502 and -0.00082 respectively. Single-gene curves even scored slightly higher overall despite losing in both donor medians. None of the additional comparisons can replace the primary prediction.

## Reproduce

After [installation and data retrieval](../README.md#run-the-experiments), run the following commands from the repository root. Only the verified Sprox-seq archive is read. The run checks the earlier ensemble’s overall score and both donor medians against the published results.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m space_temp.night_balance --data data --out runs/night/balance
diff -r results/night/balance runs/night/balance
python -m unittest discover -s tests -p test_night_balance.py
```

[Protocol](night-balance-plan.md) · [Code](../src/space_temp/night_balance.py) · [Tests](../tests/test_night_balance.py) · [Validation grid](../results/night/balance/grid.csv) · [Choices](../results/night/balance/choices.csv) · [Prediction fingerprints](../results/night/balance/predictions.csv)

[Summary](../results/night/balance/summary.csv) · [Decisions](../results/night/balance/decisions.csv) · [Donor medians](../results/night/balance/medians.csv) · [Proteins](../results/night/balance/targets.csv) · [Proteins by donor](../results/night/balance/donors.csv) · [Individual images](../results/night/balance/fields.csv)
