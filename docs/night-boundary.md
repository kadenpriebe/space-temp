# Knowing where to predict mattered more than waiting for feedback

Suppose a lab cares about one region of a tonsil section but cannot take protein measurements inside it. The entire section already has an RNA map. Where outside the region should the lab take 15 protein readings?

**Planning around that region helped. Waiting for each protein result changed little.** On 256 fresh hidden-region masks the rank correlation rose from 0.71588 for general coverage to 0.72508 for coverage aimed at the target region. A policy that also used the incoming readings scored 0.72531.

## What changed in the experiment?

We used the [same reference and correction model](night-learn.md) for every new plan. Each method had the same five initial sites and could pick ten more from the same candidate pool. Every reading gave eight estimates of protein abundance. No target protein was available for choosing locations or making predictions.

The [new policy](night-boundary-plan.md) knows which spots need predictions, along with their positions and RNA values. It groups target spots with similar predicted levels of each protein. An observation that would raise every spot in a group equally would leave their order unchanged. The policy favors measurements expected to distinguish the spots within a group.

- **Fixed ranks** groups the spots using only the reference map. The entire batch can be chosen before reading any proteins.
- **Feedback** revises the groups after each result. **Shuffled** misassigns the measured errors when choosing a site, then uses the correct readings to predict.
- **Target coverage** skips the rank groups and reduces uncertainty over the target spots. **General coverage** instead reduces uncertainty over the full candidate pool. Both can be planned in advance.

## What happened at 15 sites?

Each column gives mean Spearman correlation over eight markers and masks. We average sections within donors and donors equally. Higher is better. Both the 32 original masks and 256 new masks per section and task hide one quarter of the section. These are new locations on the same two donors.

| Site plan | Original scattered | Original region | Fresh scattered | Fresh region |
| --- | ---: | ---: | ---: | ---: |
| Reference alone, zero readings | 0.72014 | 0.71989 | 0.71920 | 0.70882 |
| RNA coverage, earlier predictor | 0.72811 | 0.72430 | 0.72713 | 0.71367 |
| RNA coverage, shared predictor | 0.73966 | 0.72594 | 0.73848 | 0.71613 |
| Random | 0.73658 | 0.72602 | 0.73534 | 0.71398 |
| General coverage | 0.74030 | 0.72527 | 0.73957 | 0.71588 |
| Target coverage | 0.74109 | 0.73405 | 0.74038 | 0.72508 |
| Fixed ranks | 0.74144 | 0.73371 | 0.74063 | 0.72516 |
| Shuffled | 0.74155 | 0.73393 | 0.74074 | 0.72521 |
| **Feedback** | **0.74161** | **0.73406** | **0.74098** | **0.72531** |

The [original goal](night-plan.md) required a gain of 0.010 over both RNA coverage comparisons in both original tests. Feedback gained **0.00196 for scattered spots and 0.00812 for regions** over the same predictor. It gained 0.01350 and 0.00976 over the earlier predictor. It missed the goal.

The separate feedback test also missed. The gain over Fixed ranks ranged from 0.00015 to 0.00035, below the required 0.002. Feedback and Fixed ranks shared 9.46 out of ten additional sites on average for fresh regions, and 8.44 for fresh scattered spots. They made very similar choices.

**Target coverage beat general coverage on 239 of 256 fresh regional masks**, with a mean gain of 0.00919. For scattered masks the gain was 0.00081 with 151 wins. These paired comparisons average the two donors for each mask. They suggest a useful role for knowing the particular region of interest in advance. They cannot establish savings in laboratory time, costs or tissue damage.

## Reproduce

After [setup](../README.md#run-the-experiments), run from the repository root. The code checks the original masks against earlier published baselines before writing tables.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_boundary --data data --out runs/night/boundary
diff -r results/night/boundary runs/night/boundary
```

[Policy](../src/space_temp/night_boundary.py) · [Tests](../tests/test_night_boundary.py) · [Summary](../results/night/boundary/summary.csv) · [Donors](../results/night/boundary/donors.csv) · [Paired contrasts](../results/night/boundary/paired.csv) · [Shared locations](../results/night/boundary/shared.csv) · [Decision](../results/night/boundary/decision.csv)
