# Does choosing a different model for each protein help?

**No gain on the external sections.** Letting each protein pick its own pair of predictors improved the scores used to choose models. Both scores fell when we tested them at the third lab. We kept the [previous spatial models](search-transfer.md).

| Protein inputs | Source labs, one model | Source labs, ensemble | Third lab, one model | Third lab, ensemble |
| --- | ---: | ---: | ---: | ---: |
| As supplied | 0.719 | 0.725 | 0.501 | 0.495 |
| Six visible shares in training and testing | 0.438 | 0.490 | 0.354 | 0.328 |

Each score averages rank correlations. The source scores guide selection and can be optimistic. The external average covers seven markers on each of two SpatialGlue sections. The ensemble lost on both sections under both input rules. These tissue sections were already used during exploration, so this is a follow-up on known samples.

## How the comparison works

1. Reuse the [72 spatial candidates](../src/space_temp/sweep_transfer.py) from the first search. For each, train on Tay and score on Coskun, then swap. Save the predicted order of locations within each field.
2. Rank models by either the mean score over all proteins, the individual protein score, or a mixture of the two. Try weights of 0, 0.25, 0.5, 0.75 and 1 on the individual score and average the predicted ranks of the top 2, 4, 8, 16 or 32 models.
3. Pick one of these 25 rules per input setting on the source labs alone. Both chose the top two models per protein with full weight on that protein's score. Refit the chosen models on both sources. Only then score their average rank on SpatialGlue.

A future test would need fresh labs or donors. Increasing the number of combinations tried on these two validation labs gives the selection procedure more opportunities to fit their particular chemistry.

## Reproduce

After [installing the package](../README.md#run-the-experiments) and running `space-temp-fetch --data data`, run the following.

```sh
OPENBLAS_NUM_THREADS=1 python -m space_temp.transfer_ensemble --data data --out runs/search/ensemble
```

[Source scores](../results/search/ensemble/search.csv) · [Chosen models](../results/search/ensemble/choices.csv) · [External results](../results/search/ensemble/sections.csv)
