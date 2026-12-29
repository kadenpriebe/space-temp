# Do the readings need to be matched to the right spot?

**Yes for this particular correction.** We left all 15 sites in place and shuffled the observations among them. Only the correctly matched readings improved on using the other donor alone. We saw the same pattern in both [donor averages](../results/search/site/donors.csv) under each way of hiding spots.

| What the prediction model gets | Scattered test spots | Hidden region | Average |
| --- | ---: | ---: | ---: |
| Other donor alone | 0.72014 | 0.71989 | 0.72002 |
| New protein panels assigned to random measured sites | 0.70958 | 0.70944 | 0.70951 |
| Correct panels, but their estimated corrections reassigned | 0.71875 | 0.71847 | 0.71861 |
| Correctly paired protein panels | 0.72811 | 0.72430 | **0.72621** |

The second control keeps the size and direction of each correction intact. It breaks the link between **where** the reference model was wrong and **where** we apply that information. A model that benefited just from the distribution of correction sizes would have less reason to suffer here.

## What the result means

The matched correction beat the reference by **0.00619** on average. The shuffled panels actively hurt, so comparing only against them would overstate the benefit of new measurements. These controls show that the pairing carries information in this replay. Cell composition, sampling differences or local assay biases could all contribute. They cannot tell us that the signal is unique to a donor, or that repeated measurements of living tissue are needed.

## Reproduce

We reuse the [reference model, profiles, folds, scoring and quarter correction](search-calibration.md). The coverage plan depends only on the RNA map. For each of 32 masks of each kind, 32 permutations move whole eight-marker vectors among the same 15 spots. The two controls use the same permutations. A random permutation can leave individual sites fixed. We average permutations within each mask. These are exploratory diagnostics on repeated samples from two donors.

After [installation](../README.md#run-the-experiments), run the following commands.

```sh
space-temp-fetch --data data
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.site_control --data data --out runs/search/site
```

[Source](../src/space_temp/site_control.py) · [Summary](../results/search/site/summary.csv) · [By donor](../results/search/site/donors.csv)
