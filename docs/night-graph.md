# Do learned neighborhoods help predict protein maps?

**Nearby RNA matters, but the graph model missed the target.** Its score fell from 0.69991 to 0.62686 when we reassigned neighborhoods. The earlier model already used spatial averages and scored 0.70607. We wanted at least 0.72107 with exactly the same 22 genes.

## What we trained

Each spot has a vector of RNA measurements. A network first transforms those values into features for that spot. It then combines the features with two weighted neighborhood averages. Some models repeat this step so that a second ring of neighbors can contribute. The final predictions are eight protein estimates derived from proximity counts. None of the held-out donor's protein measurements enter training.

The [plan](night-graph-plan.md) specified 32 configurations, five checkpoints and three initializations. We train within one donor, using either whole images or quadrants for validation, then refit the five chosen configurations on the complete training donor. Swap the donors and repeat. The primary model averages predicted ranks.

| Model | Overall | Hold out A+B | Hold out D | Within small tiles |
| --- | ---: | ---: | ---: | ---: |
| Earlier spatial ensemble | 0.70607 | 0.69675 | 0.73879 | 0.66063 |
| **Graph ensemble** | **0.69991** | **0.70462** | **0.74102** | **0.66213** |
| Same network with neighbors removed | 0.62514 | 0.59451 | 0.64315 | 0.57704 |
| Neighborhoods randomly reassigned | 0.62686 | 0.60049 | 0.63728 | 0.57316 |
| Single configuration chosen on training data | 0.70253 | 0.70494 | 0.74621 | 0.66142 |
| Equal blend of graph and earlier ensemble | 0.70676 | 0.70701 | 0.74401 | 0.66777 |

Higher rank correlation is better. Each donor median increased, yet the overall score fell. That can happen because the overall score first averages the two donors for each protein, then takes the middle of those eight numbers. Different proteins occupy the middle in each donor. CD4 improved from 0.718 to 0.745 overall while PD1 fell from 0.674 to 0.630. The last column tests whether predictions capture [variation within local areas](search-cognate.md).

## What the controls mean

The network has a harder time when nearby spots are missing or unrelated. That finding is compatible with smoother cell composition across the tissue, common technical artifacts or biology. We cannot tell which cells influence one another from a fixed image. The controls share the hyperparameters selected for the real graph. Their scores do not bound every possible model that uses the local spot alone.

All ten [chosen configurations](../results/night/graph/choices.csv) used the wider neighborhood pair and stopped at the last available checkpoint of 220 steps. A longer fit with broader neighborhoods is worth a separate test. These are two familiar donors, so repeated tuning does not create a new validation cohort.

## Reproduce

Use the [original spatial data](search-links.md) and run

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_graph --data data --jobs 2 --out runs/night/graph
```

[Code](../src/space_temp/night_graph.py) · [Tests](../tests/test_night_graph.py) · [All configurations](../results/night/graph/grid.csv) · [Summary](../results/night/graph/summary.csv) · [Donor medians](../results/night/graph/medians.csv) · [Markers](../results/night/graph/targets.csv) · [Donor and marker](../results/night/graph/donors.csv)
