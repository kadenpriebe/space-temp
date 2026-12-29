# What the 85 training reporters taught us

**The development models benefited from earlier readings. A model that ignored the order of the earlier frames won the spatial history search.** The main open question is whether this transfers to [30 reserved reporters](night-catalog.md). The numbers below concern development genes only.

## What survived model selection?

Each row uses the same 22,774 scorable tracks. Lower error is better. The scale is one interquartile range of brightness at the cutoff in each recording. We give each gene equal weight after averaging cells within a recording and recordings within each gene.

| Visible data | Selected network | Development error | Best linear error |
| --- | --- | ---: | ---: |
| Current image | Summary statistics | 0.58301 | 0.63057 |
| All five images | Summary statistics | 0.54583 | 0.58775 |
| First and current images | Summary statistics | 0.56586 | 0.61326 |
| Five readings without neighbor summaries | Ordered inputs | 0.54658 | 0.59015 |
| Middle images scrambled | Ordered inputs | 0.54570 | 0.58770 |

The summary network receives the current features and their mean and standard deviation over time. The ordered network receives separate entries for each time point. Both are feedforward neural networks. The [search](night-atlas-fit-plan.md) also allowed a gated recurrent model, a learned averaging filter and simple baselines. Every selected network used 64 hidden units, smooth absolute loss with transition 0.1 and the last checkpoint at 1,600 updates. This choice alone cannot tell us if further training would help.

Of 27,769 possible development tracks, 22,774 kept a continuous name and had a usable target. One recording, `20071106_tbx-38_3`, had no scoreable four-frame follow-up. All 85 genes remained represented in the other 152 recordings. The four validation folds gave us 1,396 configuration and fold scores including unfitted baselines. We fit 960 neural networks before the final refits, counting each initialization separately.

## Holding back the answers

We refit the winners on development recordings only. We committed [prediction fingerprints](../results/night/atlas/predictions.csv) for **all 8,190 eligible nuclei in 45 reserved recordings** before opening the later brightness values. They bind the recording, nucleus, reporter, cutoff, center, scale, predictions from each arm and diagnostic forecasts, including the plain five-reading average. They do not require any future survival check.

During testing we corrected a bookkeeping error in the development movie count and a name collision between the cell-only prediction and the nucleus identifier. We rebuilt the lock after these fixes and verified that the development grid gave identical model selections. The code checks every candidate, its fold counts and its place in the [fixed search order](night-atlas-fit-plan.md). Scoring must reproduce each per-recording fingerprint before reading any target.

## Reproduce

The run used Python 3.12.16, PyTorch 2.6.0 CPU, NumPy 2.3.5, pandas 2.2.3 and SciPy 1.17.0. Floating point differences can change a seven-decimal fingerprint. From the repository root, run

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_atlas_fit --data data/EPIC-2011.zip --jobs 3 --out runs/night/atlas
diff -r results/night/atlas runs/night/atlas
```

For the shorter route, add `--grid results/night/atlas/grid.csv` to reuse the saved validation scores. This recreates the four other tables. The saved [grid](../results/night/atlas/grid.csv) has SHA-256 `413de966ff2ffc9e1610faba9a49ce62ab0bc92967f0ee1dd3b35bf893e3a524`.

[Code](../src/space_temp/night_atlas_fit.py) · [Tests](../tests/test_night_atlas_fit.py) · [Retention](../results/night/atlas/development.csv) · [Candidate scores](../results/night/atlas/rank.csv) · [Selections](../results/night/atlas/selection.csv)
