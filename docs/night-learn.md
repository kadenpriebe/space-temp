# Can one donor teach us where to measure in the next?

**We found a better way to use 15 protein measurements. We found little reason to wait for each reading before choosing the next spot.** On scattered test spots, the learned feedback strategy improved rank correlation by 0.01196 over our earlier workflow. Changing how we corrected the map while keeping every site fixed accounted for 0.01155 of that gain. Letting the readings guide the next choice added just 0.00041.

We started with an RNA map of a tonsil section and a protein map predicted from another donor’s data. Each strategy measured eight protein estimates at the same five starting sites, then picked ten more sites. We scored how well the predicted levels ranked the remaining test spots for each protein.

## What improved the map?

The [earlier predictor](search-calibration.md) used RNA similarity to estimate the errors in the original map and added a quarter of that correction. The new predictor combined RNA similarity and physical proximity equally and added half the correction. These two changes went together, so we cannot assign a separate benefit to each.

| Selection rule | Original scattered | Original region | Fresh scattered | Fresh region |
| --- | ---: | ---: | ---: | ---: |
| Reference alone, zero sites | 0.72014 | 0.71989 | 0.71966 | 0.71330 |
| RNA coverage, earlier predictor | 0.72811 | 0.72430 | 0.72785 | 0.71810 |
| RNA coverage, new predictor | 0.73966 | 0.72594 | 0.73941 | 0.72079 |
| Physical coverage | 0.73859 | 0.72497 | 0.73895 | 0.71943 |
| Combined RNA and physical coverage | 0.74030 | 0.72527 | 0.73985 | 0.72035 |
| Random | 0.73658 | 0.72602 | 0.73581 | 0.71875 |
| Learned plan set before seeing readings | 0.73972 | 0.72630 | 0.73961 | 0.72116 |
| **Learned feedback** | **0.74007** | **0.72715** | **0.73946** | **0.72106** |
| Learned feedback with errors shuffled | 0.74070 | 0.72692 | 0.73997 | 0.72117 |

All rows below the earlier predictor use the new predictor at 15 sites. Each column reports mean Spearman correlation over eight protein estimates and repeated masks. We average the two sections of donor A+B before giving each donor equal weight. The original 32 masks and 256 fresh masks per test hide a quarter of the section as either scattered spots or one region. Compare rows within a column. Fresh masks use different seeds from the [earlier feedback experiment](night-policy.md).

**Both decisions in the [predeclared plan](night-learn-plan.md) were negative.** The [feedback goal](night-plan.md) required a gain of 0.010 over RNA coverage with each predictor in both original tests, plus positive gains on fresh masks. The gain over RNA coverage with the new predictor was 0.00041 on scattered spots and 0.00121 in a region. Against the earlier predictor, the regional gain was 0.00285.

The second decision asked whether using correctly located errors helped select the next site. Scrambling those errors at each decision beat feedback on both fresh tests, as did the learned plan that never saw any errors. All strategies used correctly paired measurements when correcting the map. These small differences give us no reliable evidence that feedback helped choose sites.

## Did both donors benefit?

| Held-out donor and fresh test | Zero sites | RNA coverage, new predictor | Learned feedback | Change from coverage |
| --- | ---: | ---: | ---: | ---: |
| A+B, scattered | 0.69631 | 0.71983 | 0.72093 | +0.00109 |
| A+B, region | 0.67510 | 0.68659 | 0.68715 | +0.00057 |
| D, scattered | 0.74302 | 0.75899 | 0.75800 | −0.00099 |
| D, region | 0.75150 | 0.75500 | 0.75496 | −0.00004 |

Adding 15 sites improved both donors’ averages over the reference. Changing the selection rule helped A+B slightly and hurt D slightly. After averaging donors, feedback beat RNA coverage with the same predictor on 130 of 256 fresh scattered masks and 128 of 256 fresh regional masks. The middle 80% of scattered gains spanned −0.00511 to +0.00508. The corresponding regional range was −0.00525 to +0.00601. These ranges describe variation across masks on the same donors.

## Did the model learn anything in practice?

On the training donor, we simulated the effect of measuring one more spot. At each decision we tried 32 candidates separately and scored the change in correlation on 128 hidden training spots. In total, 3,072 practice runs generated 983,040 candidate outcomes for training. A ridge regression learned to predict those gains from the RNA map, locations, reference estimates and errors at already measured sites. A separate regression omitted the errors so the entire batch could be planned in advance.

| Training donor | Average of 32 options | Combined coverage | Learned plan | Learned feedback |
| --- | ---: | ---: | ---: | ---: |
| D | +0.000907 | +0.001115 | +0.001808 | +0.001994 |
| A+B | +0.000597 | +0.000951 | +0.001104 | +0.001380 |

These are **single-step gains during practice**. We used rules fitted in the first round to choose among 32 options at each decision in the second round. The feedback rule picked better spots on average in these simulations. Practice on A+B used one section to predict the other. Practice on D used three quadrants to predict the fourth. These within-donor tasks may favor patterns that change across donors. Improving the next step also need not improve the final map.

We refit both rules on both practice rounds before testing on the other donor. During testing, the rules chose among all remaining candidates in a pool of 320. The selection and correction code received protein results only at sites it requested. Test outcomes were reserved for scoring.

**What this supports for Space-Temp.** The strongest result here is that sparse local observations can improve a protein map when a full RNA map and a reference donor are already available. A preplanned batch is a strong comparison for any future instrument that would change its sampling locations in response to incoming readings. These are static Sprox-seq sections from two previously studied donors. The experiment cannot establish a need for repeated measurements through time, quantify cost savings or assess a new patient population.

## Reproduce

After [setup](../README.md#run-the-experiments), run from the repository root. The benchmark uses only the verified `stonsil.tar` archive.

```sh
space-temp-fetch --data data
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_learn --data data --jobs 2 --out runs/night/learn
```

[Code](../src/space_temp/night_learn.py) · [Tests](../tests/test_night_learn.py) · [All budgets](../results/night/learn/summary.csv) · [Per donor](../results/night/learn/donors.csv) · [Paired differences](../results/night/learn/paired.csv) · [Training diagnostics](../results/night/learn/source.csv)
