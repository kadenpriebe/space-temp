# With one repeat per four nuclei, start with the brightest?

**The simplest priority rule beat the learned policy at the main budget.** Repeating the brightest quarter of the starting nuclei recovered 69% of the error reduction from repeating every nucleus. The learned ranking recovered 65% and uniform random sampling about 25%. This is an offline replay of a specific fluorescence readout. The brightest-first finding is a lead for replication.

We used the same [30 held-out reporters](night-catalog.md) as the five-image study. Here we start at the first frame with at least 200 named nuclei. We allow one extra reading per selected nucleus two frames later, then predict brightness across the original field four frames from the start. We [published the choices](https://github.com/kadenpriebe/space-temp/commit/ddfd0ab198e9c8471300f0e21ded07b2084cf2f7) before seeing which cells stayed visible.

## How much value did each repeat schedule recover?

The values below are mean absolute errors in units of the starting interquartile range. Lower is better. With no repeats the error was **0.58700**. Repeating every track where possible brought it to **0.52805**. A percentage in the last column refers to the fraction of that 0.05895 gap recovered. It is not the percentage of total prediction error removed.

| Budget | Random | Spatial coverage | Local contrast | Brightest first | Learned | Learned share recovered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5% | 0.58408 | 0.58271 | 0.57338 | 0.56839 | 0.56832 | 31.7% |
| 10% | 0.58116 | 0.57906 | 0.56695 | 0.55928 | 0.56121 | 43.7% |
| **25%** | **0.57237** | **0.56668** | **0.55611** | **0.54621** | **0.54897** | **64.5%** |
| 50% | 0.55758 | 0.55221 | 0.54584 | 0.53901 | 0.53875 | 81.8% |
| 100% | 0.52805 | 0.52805 | 0.52805 | 0.52805 | 0.52805 | 100% |

The [primary goal](night-revisit-plan.md) required the learned policy to beat random by at least 1% of the no-repeat error, improve on at least 60% of genes, and beat every preplanned heuristic overall at 25%. It won against random by 3.99% of the starting error and on 27 of 30 genes. Brightest-first beat it on 19 genes and in the overall score. **The primary test therefore missed.**

## What was available?

We attempted 2,258 revisits out of 9,082 initial observations, rounding down within each recording. The learned plan obtained 2,040 repeat values. Missing values still consumed a slot. Of all the original cells, 7,391 could be scored four frames later, including 1,798 selected by the learned plan. A cell without a repeat keeps its initial forecast. Reassigning measured repeat values within the selected cells while retaining missing entries raised error from 0.54897 to 0.88696.

We compare plans on the same scorable cells. Each movie gets equal weight within its gene, then each gene gets equal weight. The random row is an exact expectation. Each cell has the same probability of selection in its field, and updating one forecast cannot affect another. We compute the weighted average of errors with and without an attempted repeat, never the error of an averaged prediction.

## What could explain this?

Bright cells can have larger absolute errors, giving them more room for improvement. A different objective, such as finding a newly activating dim cell, could favor a different plan. The benefit also includes having a reading closer to the target. It cannot isolate memory of the previous state.

Every plan used a fixed list chosen from a full first image. These results do not require waiting for one repeat before choosing another. They assume a separate cost for each nucleus and ideal access to the same cell later. They give no estimate of microscope time or phototoxicity saved.

## Reproduce

The command reconstructs the [starting forecasts and rankings](night-revisit.md), checks the update weights and all rankings against the original fingerprints, then reads the follow-up frames.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_revisit_score --data data/EPIC-2011.zip --out runs/night/revisit-score
```

[Code](../src/space_temp/night_revisit_score.py) · [Tests](../tests/test_night_revisit_score.py) · [All budgets](../results/night/revisit-score/summary.csv) · [Per gene](../results/night/revisit-score/genes.csv) · [Per movie](../results/night/revisit-score/movies.csv)
