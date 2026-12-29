# Can a different spatial model predict one measurement from another?

With the same inputs, a five-model average improved the estimates for all eight protein markers and 124 of 189 ion channels. **For ions, a model that sees only the location in the image still scored higher.** The two studies measured different tissue samples. These experiments cannot test a direct RNA-to-chemical forecast.

| Model | RNA → protein estimates | Proteins → ion signals |
| --- | ---: | ---: |
| Original, local signals | 0.62054 | 0.30903 |
| Original, local signals and four neighbors | 0.66576 | 0.31948 |
| Best single model chosen on training data | 0.69968 | 0.32656 |
| **Average of five molecular models** | **0.70607** | **0.32885** |
| Image coordinates alone | −0.00039 | 0.50831 |

The score measures how well a model ranks the locations by signal strength. Higher is better. Each study has only **two donors**. The five-model average beat the original spatial model on both donors’ median scores in both tasks. These familiar datasets are useful for model development. A separate cohort is needed to test generalization.

## How we picked the models

The [original data and scoring rules](benchmarks.md#cross-modal-prediction) stay fixed. The first study uses 22 RNA signals at 9,087 spots. The second uses eight protein markers in 839 regions across 11 images. Each prediction can use the entire map of allowed inputs.

1. **Hold out one donor.** All of that donor’s images stay out of fitting and selection. Repeat with the donors swapped.
2. **Tune on the other donor.** Leave one training image out at a time. When only one image is available, divide it at the median x and y coordinates and hold out one quadrant at a time. Compute ranks and neighborhoods separately inside each block. Quadrants share a tissue and are weaker evidence than independent donors.
3. **Compare 180 molecular candidates** in each fold. We try 30 ways of representing the data and six ridge penalties. Candidates use local values, ranks, log transforms, distance-weighted means at three scales, local variation or interactions. The spatial features use relative distances. The search separately evaluates 30 controls that can use image coordinates.
4. **Refit the five highest-scoring molecular candidates** on the full training donor. Average their predicted ranks with equal weights. The five may include the same feature set with different penalties. One selection covers all targets.
5. **Score each image** by Spearman correlation for each target. Average across images within each donor, then across donors. Report the median across targets. These are exploratory estimates. The model family was developed on these same studies.

## Why the ion result needs a control

A simple ridge model using only horizontal and vertical position and their squared distances from the image center beat the original spatial model on 179 of 189 channels. It sees no protein readings. Tissue organization, how fields were chosen or a measurement gradient could explain the result.

In a [follow-up diagnostic](../results/search/links/diagnostics.csv), we removed those position trends from training outcomes and observed features within each image, then refit the same five molecular models. Adding their predictions back to the coordinate model gave **0.48449** for ions, below the coordinate-only score of **0.50831**.

We also measured agreement after removing position trends from the predicted and observed ranks. This **partial correlation** was 0.09062 for ions and 0.72192 for protein estimates. This metric asks a different question from the main table. The held-out outcomes enter the projection only for scoring. A useful next test is to repeat the comparison on independently oriented tissue fields.

## Reproduce

After the [standard installation](../README.md#run-the-experiments), run

```sh
space-temp-fetch --data data
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.sweep_links --data data --out runs/search/links
```

[Code](../src/space_temp/sweep_links.py) · [Summary](../results/search/links/summary.csv) · [Per donor](../results/search/links/donors.csv) · [Per target](../results/search/links/targets.csv) · [Training selections](../results/search/links/selections.csv) · [Diagnostics per donor](../results/search/links/diagnostics_donors.csv)
