# Does an embryo forecasting rule travel to older recordings?

The [first learned history model](night-worm-history.md) beat a strong snapshot by just 2.73% on five dates. Which part of that advantage will survive a change of strain, reporter and imaging conditions?

This page fixes the comparison before scoring any later EPIC reporter values. We know the series metadata and the coverage of cell names over time. The published [fingerprints](../results/night/pha4/predictions.csv) bind every forecast, including controls. The model sees only the last five frames through the cutoff.

## Two studies, different jobs

| Data | Recording dates | Series used | Cells | Role |
| --- | ---: | ---: | ---: | --- |
| [Gan et al. JIM767](night-worm.md) | 5 | 9 | 1,280 | Fit from previously scored outcomes |
| [EPIC promoter fusions](https://epic.gs.washington.edu/expts/20060629_pha4_b2.html) | 8 | 8 | 1,475 | Freeze forecasts |
| [EPIC protein fusions](https://epic.gs.washington.edu/expts/20080418_pha-4_3E3C5_1.html) | 3 | 4 | 733 | Freeze forecasts |

**What transfers?** The two datasets share a CD annotation format with named nuclei, 3D coordinates and a signed fluorescence field called `blot`. EPIC has multiple pha-4 promoter constructs and the RW10425 protein fusion. A promoter-driven reporter and a tagged protein can have different kinetics. Treat the target as the recorded CD signal. No channel switch, sign reversal, or conversion to protein abundance. Recordings and strains differ across studies, while the research teams overlap.

**Which records qualify?** The [official pha-4 list](https://epic.gs.washington.edu/details/pha-4.html) has 16 series. The [bulk archive](https://epic.gs.washington.edu/bulkacce.html) contains 15 of those, missing `20080508_pha-4_3E3C5_1_L1`. This list excludes AF16 records and a [no-GFP control](https://epic.gs.washington.edu/expts/20080117_pha-4_3e3_9.html) with pha-4 in its name. Three of 15 never reach 200 named nuclei. Keep the remaining 12. The [roster](../results/night/pha4/prefix.csv) uses dates from the experiment pages, some a day later than the filename. No identical five-frame signal and position tables were found. Two series from May 8, 2008 count together as one date. Independence of recordings cannot be established from these tables alone.

## Fixed forecast

1. Start at the **first frame with 200 or more distinct named nuclei**. The median cutoff count in the training data was 197. There is no fallback to the last available frame. Only names and frame indices are used for staging.
2. Keep the exact same cell name with finite signal at each of five consecutive frames ending now, and finite 3D location now. Forecast **four frame indices ahead**. The archive lacks the original study’s elapsed-time and pixel calibration tables. Four frames may represent different durations. We keep the training convention of 5.7471 horizontal pixel units per depth step as an assumption.
3. Center on the current frame’s median and divide by its interquartile range, the difference between the 75th and 25th percentiles. Keep all current nuclei for context, including those missing earlier readings. Train on the original nine movies only. Freeze the [same mixed kernel](night-worm-history.md#implementation-and-reproduction), change in normalized signal and ridge penalty 0.01 for every fitted model. This history setting won every training split in the original study. No fitting or hyperparameter choice uses EPIC outcomes.
4. Compare the history model with three fixed snapshot controls. All use the same forecastable cells. Score only cells with the same name continuously through the target and finite signal there. Never substitute a daughter for a parent. Report track loss and bounds on how hypothetical missing readings could affect the comparison.

| Forecast | Inputs |
| --- | --- |
| Carry forward | Current signal |
| Identity | Current signal, rank and lineage name |
| Combined | Identity inputs plus 3D location and neighboring cells |
| **History** (`unordered`) | Combined inputs plus the first reading and summaries of the middle three |

**Primary test.** Compute mean absolute error in cutoff interquartile ranges. Average cells within each movie, then movies within each date, then dates equally. History must lower error by at least 5% against **each** control overall, beat all three together on **at least 9 of 11 dates**, and beat all three in each fusion group’s date average. Any unevaluable series makes the primary test inconclusive. Other forecasts cannot replace this one.

**Checks.** Swap whole histories between similarly bright cells within the same broad lineage and series using the [original pairing rule](night-worm-history.md#plan-fixed-before-fitting-this-follow-up). Pair before applying the follow-up mask. Only a rise in error after swapping supports a cell-specific interpretation. Report additional fixed baselines, an ordered model, the RW10062 subgroup and one-date-at-a-time omissions. One [series with incomplete imaging](https://epic.gs.washington.edu/expts/20070306_pha4_I2L_3.html) has much wider signal spread at cutoff. It stays in the primary test. These checks cannot distinguish noise reduction from biological dynamics.

## Reproduce the lock

From the repository root, with the project installed, run

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_pha4
diff -r results/night/pha4 runs/night/pha4
```

The code downloads and verifies both sources. Hashes cover the series, date, cell, cutoff, center, scale and forecasts sorted by cell and serialized to six decimal places. The archive is public for download. No explicit redistribution license was apparent on the bulk page. Only counts, metadata and checksums are included here. Credit to the EPIC team at the Waterston lab and [Murray et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3396369/), and to [Gan et al.](https://doi.org/10.17912/micropub.biology.001933) for the training recordings.

[Code](../src/space_temp/night_pha4.py) · [Tests](../tests/test_night_pha4.py) · [Archive verification](../src/space_temp/night_epic.py)
