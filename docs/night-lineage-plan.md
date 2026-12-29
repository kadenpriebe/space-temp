# Can a day of signaling in a cell and its ancestors predict later proteins?

A tracked cell may be younger than the history we want. After a division, both daughters share part of a signaling record. We will ask whether that older record helps predict the daughter’s later ISL1, SOX2 and NANOG levels beyond a strong snapshot and the daughter’s most recent two hours of signaling.

[Teague et al.](https://doi.org/10.1038/s41467-024-45719-9) already reported a link between integrated BMP signaling and cell fate. We test transfer of continuous marker rankings to a different recording date. This is a retrospective replay on published 2D cultures with existing tracking graphs. Before fitting, we checked archive integrity, registration and track coverage. This plan uses no scores from the held-out date.

## Freeze the cohort

Use the [paired-cell loader](night-teague.md). Train on 210827 only, then predict every eligible cell in all six fields of 220928. Those six fields are three sites in each of two wells. Only one training field matches the test condition. Neither field identity nor condition enters the model.

1. Stop six 10-minute intervals before the last live image, with fixation later. Require the same 13 observed SMAD4 ratios and uninterrupted cell identity over the latest two hours as in the [short-history test](night-endpoint-plan.md).
2. Walk backward through the live graph at the cutoff. Follow a unique incoming link, including through earlier divisions. Never substitute a sister or fill a missing reading. The day contains 145 possible observations including both endpoints. Require at least 131 finite ratios, at least 29 in each six-hour block of lags 0–35, 36–71, 72–107 and 108–143 frames, and finite readings at lags 0, 36, 72, 108 and 144. All comparisons share these cells. The input-only counts are 599 training and 359 test cells.
3. Use the wider **registered** roster for the primary test. It permits a full day of observed ancestry without requiring a track back to the movie’s start. After prediction, require a unique, continuous, unbranched path over the final six frames and a unique fixed-cell match. Keep a count of every loss. Score the same frozen predictions also on the narrower stored-history subset.

## Compare the information sources

The current image supplies SMAD4, nuclear H2B, size, shape, position, local density and the SMAD4 distribution among up to six nearest other nuclei with measured signal. Ordinary tracking supplies a day of H2B, morphology, movement, local density, data coverage, branch count and time since the last observed branch. No earlier SMAD4 enters this tracking control.

| Model | What it sees |
| --- | --- |
| Snapshot | Current image alone |
| Tracked | Current image and ordinary tracking |
| Recent | Tracked plus the latest two hours of focal SMAD4, summarized by mean, spread, first reading and trend |
| Twelve hours | Recent plus the mean from lags 13 through 72 |
| Sparse | Recent plus the mean from exactly 6, 12, 18 and 24 hours ago |
| **Day** | Recent plus the mean of all measured SMAD4 values from lags 13 through 144 |
| Reassigned | Replace the day model’s extra mean with a different founder’s matched mean |
| Sorted and ordered | Day plus the means in four successive blocks of 33 earlier slots, supplied either by magnitude or in time order |
| Spatial | Day plus the earlier mean of neighbors’ SMAD4 at the lineage’s observed positions |

The day mean estimates accumulated signal over a common interval with gaps. We do not assume the signal between observations. The four blocks span the 22 hours preceding the recent window. For reassignment keep the day model fixed. Assign earlier means one to one within each test field by minimum total squared distance on ranks of current SMAD4, recent mean and branch count. Forbid the same observed founder. Match before checking outcomes.

## Training and decisions

Rank inputs within each field’s entire eligible roster. Rank each training marker among the registered outcomes within its field. Train equally weighted fields and equally weighted cells within each field. Fit kernel ridge regressions using linear similarity or a half-linear, half-Gaussian mixture on centered ranks. Search penalties 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1 and 0.3 with the same budget for every fitted arm. Select separately per arm by mean three-marker Spearman correlation leaving one training field out at a time. Refit on the four training fields. Freeze every forecast before resolving test labels.

Score each marker by Spearman correlation across registered cells within each field, using zero for a constant prediction. Average fields within each well, then wells and markers equally. A constant target or fewer than five scored cells in any field makes the corresponding test inconclusive. Report the wells, markers and field counts individually.

**Primary target.** Day must improve on both Tracked and Recent by at least 0.030 in mean correlation, beat both in each well, and beat both for at least two markers. A cell-specific interpretation also requires improvement over Reassigned in both wells. For dense sampling require Day to beat Sparse by 0.020 overall and in direction in both wells. Apply that same margin and well rule to Ordered versus both Sorted and Day for chronology, and to Spatial versus Day for neighborhood history. No secondary arm can replace Day.

**Dependence checks.** Define each observed founder as the earliest reachable ancestor before the cutoff, including founders first visible after frame one. Show the number of distinct founders and 24-hour ancestors. Repeat scoring after averaging predicted and measured ranks within each founder family, giving each family one vote. Also score a single representative per founder, the lowest eligible cutoff ID chosen before any follow-up check. These checks test sensitivity to related cells. Two wells from one held-out date do not establish cross-lab reproducibility.
