# Where should we measure if we have no RNA map?

**Choose sites for the region you care about.** At 15 protein readings this helped even when we used only coordinates to plan and reconstruct. Adding a full RNA map did far more for predicting proteins at fixed sites than for choosing different sites.

We [fixed the test](night-position-plan.md) before drawing 128 new regions per section. Hide a quarter of each section and allow 15 protein measurements at 320 possible spots outside it. **General** spreads the measurements to reduce uncertainty across the candidates. **Targeted** concentrates on reducing uncertainty in the hidden region. Both share the first five sites. Neither sees proteins when planning.

Without RNA, we use the locations and the ranks of those 15 readings to predict the rank at each hidden spot. Nearby spots carry more weight. We score Spearman correlation in the hidden region, averaging across markers and masks. We average sections within donor for Sprox-seq, then give the two donors or two external sections equal weight.

## Does targeting help on its own?

| Study | General | Targeted | Gain | Smaller gain across donors or sections | Masks improved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sprox-seq tonsil | 0.13344 | 0.26907 | +0.13563 | +0.11015 | 124 / 128 |
| External tonsil | 0.06872 | 0.13109 | +0.06238 | +0.05051 | 100 / 128 |
| External lymph node | 0.05147 | 0.08102 | +0.02955 | +0.02369 | 83 / 128 |

All three cleared 0.002 overall and improved in both donors or both sections. A simpler predictor that weights each reading by inverse squared distance also improved with targeting, by 0.14807, 0.06116 and 0.01592 respectively. Absolute correlations remained low.

## Where did RNA help?

Keep the same 15 targeted sites chosen by position. First use RNA similarity to help spread the measured protein ranks across the hidden region. Then add the reference trained on other tissue and the [earlier correction](night-budget.md). Only in the last column do we let RNA change the 15 sites.

| Study | Positions only | Add RNA similarity | Full predictor at same sites | Full predictor with RNA in planning |
| --- | ---: | ---: | ---: | ---: |
| Sprox-seq tonsil | 0.26907 | 0.56484 | 0.72224 | 0.72398 |
| External tonsil | 0.13109 | 0.40346 | 0.45059 | 0.46123 |
| External lymph node | 0.08102 | 0.14022 | 0.21982 | 0.22588 |

The full predictor gained **0.45317, 0.31949 and 0.13880** over positions at the same sites. All cleared 0.010 and improved in both donors or sections. Changing the plan added 0.00175, 0.01064 and 0.00605 on average. One lymph node section lost 0.00204 when RNA changed the plan.

**Would we still buy 15 protein readings if we already had RNA?** The reference alone scored 0.70869, 0.40693 and 0.22498. In lymph node, adding the position-selected readings reduced this to 0.21982. Even with RNA in the plan, the gain over the reference was only 0.00089, with one section losing 0.01015.

These comparisons reuse seven sections. More masks give us more regions to test on the same tissue. The RNA arm gets a full map, other-tissue training and a different predictor. The gains measure the value of that combination under these models. They cannot price the map or show a need for repeated measurements over time.

## Reproduce

Use the [source setup](../README.md#run-the-experiments) and [external data setup](night-paired.md#reproduce). The comparison reads RNA for the arms that use it. The coordinate-only function also works without RNA. A separate replay opening no RNA expression matrix gave identical scores for all 896 masks and both coordinate predictors.

All 28 [archived checks](../results/night/position/archive.csv) matched the earlier [distance experiment](night-distance.md). A repeat with reverse retrieval order reproduced all nine tables.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -p test_night_position.py
python -m space_temp.night_position --data data --out runs/night/position
diff -r results/night/position runs/night/position
python -m space_temp.night_position --data data --check-positions results/night/position/sections.csv
```

[Code](../src/space_temp/night_position.py) · [Tests](../tests/test_night_position.py) · [Decisions](../results/night/position/decisions.csv) · [All scores](../results/night/position/summary.csv) · [Contrasts](../results/night/position/contrasts.csv) · [Masks](../results/night/position/masks.csv)

[Donors](../results/night/position/donors.csv) · [Individual comparisons](../results/night/position/donor_contrasts.csv) · [Sections](../results/night/position/sections.csv) · [Markers](../results/night/position/markers.csv)
