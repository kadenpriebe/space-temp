# Can an organoid forecast travel to new conditions?

The [original forecast](temporal.md) used three recordings of mouse intestinal organoids. Kok and colleagues released 19 additional recordings in different experimental conditions. **Seventeen movies have 244 tracks suitable for making predictions at the four-hour cutoff.** This count says nothing about how many of those tracks remain measurable four hours later.

All the recordings come from the same [study](https://doi.org/10.1038/s41467-026-80220-5) and [Zenodo release](https://zenodo.org/records/21320892). They can test whether earlier findings hold under changed conditions. They cannot establish transfer to a new laboratory or independent donors.

## What is available by hour 4?

| Source group | Recording names | Usable movies | Positions measured at cutoff | Forecasts possible |
| --- | --- | ---: | ---: | ---: |
| Paneth cell ablation | rnd351xy03, rnd384xy04, rnd420xy04, rnd420xy07, rnd423xy01, rnd432xy03 | 6 of 6 | 108 | 84 |
| Ablation with palbociclib | rnd459xy07, rnd459xy08, rnd462xy05, rnd469xy08 | 4 of 4 | 89 | 69 |
| IWP2 | WKS220_xy06, 07, 10 | 1 of 3 | 46 | 32 |
| CHIR | WKS220_xy11, 12, 14 | 3 of 3 | 33 | 22 |
| WntCond | WKS220_xy16, 18, 19 | 3 of 3 | 41 | 37 |

WKS220_xy07 has gaps in its first 21 frames. WKS220_xy10 lacks a usable reading at the cutoff. Both stay in the [audit table](../results/night/perturbations/prefix.csv). All 244 eligible histories have measurements at every frame from 0 through 20.

The six ablation recordings cover five distinct filename prefixes. The four with palbociclib cover three. The remaining nine recordings share the prefix WKS220. These are conservative groups for reporting. Identical prefixes may share a recording session, while different prefixes do not prove that samples came from different animals. Each additional movie has a distinct filename and checksum. Its initial set of measured coordinates differs from those of the three original movies.

## Which clock and signal do we use?

- **Clock.** Count 20 frames from recording start to the forecast cutoff and another 20 to the target. Frame intervals from the archive range from 11.959 to 12.030 minutes. The recorded ablation markers occur at frames 2 through 15. Hour 4 means approximately four hours after recording starts. Elapsed time after ablation varies by movie.
- **Signal.** Follow the default intensity field used in the authors’ analysis scripts. [OrganoidTracker v2.1.0](https://github.com/jvzonlab/OrganoidTracker/blob/v2.1.0/organoid_tracker/position_analysis/intensity_calculator.py) stores integrated signal in `intensity` and sampling volume in `intensity_volume`. We divide those values and scale by the median across **all** valid positions in that movie at frame 20. As in the original benchmark, skip stored whole-experiment background corrections and intensity multipliers. These measurements are relative fluorescence derived from tracking files. They are neither calibrated transcript counts nor raw microscope pixels.
- **Assignment.** The archive’s two ablation `.autlist` files and the IWP2, Chir and WntCond lists define the groups. The figure 1jk, 1l, 3c, 3d and 3f analysis scripts identify the reporter. The authors’ figure calculations use their own normalization and filtering. Here we keep the forecast definition unchanged from the three development movies.
- **Linkage.** V1 files store graph edges. Follow only consecutive, unbranched positions. V2 files store trajectories explicitly. Keep children after division separate. Up to the cutoff, require a track from frame 0 and valid signals at frames 0, 10, 18, 19 and 20. Derive neighbors from all valid measured positions in the relevant frame. Curated tracks may themselves reflect later information, even with this cutoff in place.

## Reproduce the cutoff audit

After [installation](../README.md#run-the-experiments), run the following command. The downloader checks two byte ranges in the pinned Zenodo ZIP, about 2.2 MB combined, and verifies each extracted file independently. Pass `--archive path/to/KokZhengWntDifferentationTimer.zip` to use a complete local archive instead.

```sh
python -m space_temp.temporal.perturbations --data data/perturbations --out runs/night/perturbations
```

The [loader](../src/space_temp/temporal/perturbations.py) checks full-file integrity but passes only frames 0 to 20 to feature construction. The audit command never resolves targets. Its [synthetic tests](../tests/test_perturbations.py) check that changing later links and measurements leaves the predictor inputs unchanged.

## How to keep the test separate

1. Freeze model choices on the original three movies. Use `load_prefix(path)` to obtain the cropped document, forecast rows and counts for one additional movie. Skip feature construction for empty rows. For complete histories, `space_temp.sweep_time.prefix(doc, rows)` adds the original spatial predictors. Freeze predictions for every usable row indexed by `(movie, track)`.
2. Only after freezing those predictions, call `resolve_outcomes(path)` for each movie. Join the returned rows by the same keys and retain every forecast in the accounting. Report how many tracks survive. The resolver records a missing target, a merge, a branch, or an ended or interrupted track. V2 trajectories may end at a division without labeling the reason.
3. Score all models on the same rows with status `ok`. Use the 10 ablation movies for the primary comparison. Average errors within each movie, then within each of the eight acquisition prefixes, then across prefixes. Show each condition separately. Report WKS220 as a separate sensitivity analysis. Its single prefix and two excluded fields limit interpretation.

The primary comparison proposed before opening any new outcomes asks whether averaging hours 0 and 4 beats carrying hour 4 forward to hour 8. Look for at least 5% lower mean absolute error overall and a decrease within both ablation groups. A better prediction of future brightness under altered conditions would support a contribution from history. It would not identify a causal effect of a specific intervention.
