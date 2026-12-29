# Can a protein map learned in two labs transfer to a third?

**Matching the way we express the six visible proteins mattered more than model complexity.** When we rescaled only the test data, a new ridge model scored 0.166. Applying the same rule during training raised that to 0.315 with the model settings held fixed. Choosing the penalty on the source labs brought it to 0.354.

This result concerns a **sensitivity test**. On the original processed data, the new spatial model scored 0.501, slightly below the earlier spatial ridge score of 0.505. The two settings answer different questions.

## What changed

Imagine the six visible markers at a spot sum to 100 units. A reading of 20 becomes a share of 0.20. If every visible reading doubles, that share stays the same. This removes a common scaling factor but also discards the total amount of signal. The hidden marker never enters our six-marker total.

The [original benchmark](benchmarks.md) tried this change only on the external test sections. We repeated it with the same transformation on the Tay and Coskun training inputs. The target, locations and [two SpatialGlue sections](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE263617) stay fixed. Each number below is the mean Spearman rank correlation across seven hidden marker maps in two sections. Higher is better.

| How inputs were processed | Local only | Shuffled neighbors | Real neighbors |
| --- | ---: | ---: | ---: |
| As supplied | 0.498 | 0.498 | 0.501 |
| Shares at test time only | 0.173 | 0.173 | 0.166 |
| Shares for training and testing | 0.331 | 0.330 | 0.354 |

With matched shares, neighbors helped on 13 of 14 maps. The spatial average reached 0.343 and 0.364 on the two sections. Training on Tay alone gave 0.265, Coskun alone 0.338, and both together 0.354. Each single-lab model uses the same settings selected across both source labs.

## Which change helped?

After the initial comparison, we crossed the two training rules with the two selected ridge penalties. Every row below uses the **same visible-only test inputs**, Gaussian ranks and six neighbors.

| Training input | Penalty 0.005 | Penalty 0.5 |
| --- | ---: | ---: |
| Original signal | 0.166 | 0.139 |
| Six-marker share | 0.315 | 0.354 |

Changing the penalty alone lowered the score with original training data. The gain from matching the inputs appears at both settings. CD8 reached 0.662 with matched inputs while CD27 reached only 0.085. A useful average can still hide a poor prediction for a specific protein.

## How we selected models

1. Train on Tay and score on Coskun, then swap. Weight labs equally, donors equally within each lab, and fields equally within donor. Remove every Tay probe pair involving the hidden marker before constructing the six inputs.
2. Search 84 combinations per input rule. Compare three transforms (ranks, Gaussian ranks and partially whitened ranks), seven feature sets (local, 6, 18 or 36 neighbors, all three scales, multiscale plus local spread, or multiscale plus quadratic terms), and four ridge penalties (0.0005, 0.005, 0.05, 0.5).
3. Select the best local and spatial models separately, averaging all markers. Both chose Gaussian ranks. The spatial winners used the six nearest neighbors. Penalties were 0.005 for original inputs and 0.5 for shares. Refit on both sources and report all three input settings above.
4. As a stress check we repeated source validation with synthetic noise on the visible validation inputs only. We added normal noise with standard deviation 0.6 to normal scores before re-ranking. The spatial winners stayed the same. An exploratory blend of original and share predictions failed to beat original inputs on the source labs, so we did not evaluate that blend externally.

The two external sections were already used in exploratory work. They provide no independent confirmation. Test features use the whole visible map within each field. The stored measurements were already processed, so we still need raw antibody counts and new tissue to check for information leakage. The 14 maps share tissue and cannot be treated as independent biological replicates.

## Reproduce

After [installing the package](../README.md#run-the-experiments), run the following from the repository root. Add `--source-only` to the second command to stop before reading either external section.

```sh
space-temp-fetch --data data
OPENBLAS_NUM_THREADS=1 python -m space_temp.sweep_transfer --data data --out runs/search/transfer
```

[Search tables](../results/search/transfer/) · [Scores by section and marker](../results/search/transfer/sections.csv) · [Summary](../results/search/transfer/summary.csv) · [Code](../src/space_temp/sweep_transfer.py)
