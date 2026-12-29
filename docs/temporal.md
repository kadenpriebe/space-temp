# Does earlier Axin2 reporter history help predict brightness four hours ahead?

This standalone experiment uses three intestinal organoid recordings from [Kok and colleagues](https://doi.org/10.1038/s41467-026-80220-5). The mean of readings at hours 0, 2 and 4 improved on carrying the hour 4 reading forward in all three movies. Fitting weights to those readings gave a similar result. Averaging could reduce measurement noise, so the comparison leaves open how much the model learns about temporal ordering.

## Reproduce

From the repository root with the package installed, run

```sh
python -m space_temp.temporal.get_tracks --out data/tracks
python -m space_temp.temporal.forecast --data data/tracks --out runs/temporal.csv
```

The downloader requests about 0.8 MB from the [pinned Zenodo archive](https://zenodo.org/records/21320892) and verifies three SHA-256 digests. If a network blocks range requests, download the complete ZIP and pass its path as the first argument to the download command. No images are required. Compare the output with the [reference scores](../results/temporal/temporal.csv).

## Design

- Divide integrated intensity by assigned voxel count. Scale each movie by the median of all valid measurements at hour 4, including positions without complete tracks. Predict the scaled reading at hour 8. This is a fluorescence proxy. It cannot establish transcription rate, WNT activity or cell fate.
- Use a common cohort for every comparison. Require a single uninterrupted track starting at frame 0 and continuing through frame 40, with valid readings at frames 0, 10, 18, 19, 20 and 40, spaced 12 minutes per frame. Only 18/47, 17/61 and 21/62 hour 4 positions qualify. This selects 56 of 170 positions using future track availability. Curated tracking, division and loss to follow-up may bias the sample.
- Fit weighted ridge regression with penalty 1 and training-only standardization. Each training movie has equal total weight. Exclude the test movie, then repeat excluding all movies sharing its filename date. The second evaluation has just two distinct dates. Neither split establishes generalization across donors.
- Compare current brightness, three recent readings (minutes 216, 228 and 240) and longer history (minutes 0, 120 and 240). Spatial features use the five nearest other measured positions in physical 3D coordinates at hour 4. These positions need not be adjacent cells or Paneth cells. Geometry adds mean distance to those positions and imaging depth.

## Results

Mean absolute error is in units of the movie's hour 4 median. Each movie gets equal weight even in the date sensitivity check.

| Predictor | Held-out movie | Held-out date |
| --- | ---: | ---: |
| Carry forward | 0.19283 | 0.19283 |
| Current reading, ridge | 0.21806 | 0.23896 |
| Three recent readings, ridge | 0.21590 | 0.23528 |
| Three spaced readings, average | 0.15753 | 0.15753 |
| Three spaced readings, ridge | 0.15796 | 0.15891 |
| Spaced readings plus neighbor mean, ridge | 0.16171 | 0.15848 |

Adding neighbors gave no consistent improvement across splits. The CSV also reports root mean squared error and direction relative to hour 4. Balanced accuracy averages the rising and falling hit rates. Direction is undefined for carry-forward predictions. With three movies, these comparisons are exploratory. No CONCERT weights or spatial transcriptomes enter this experiment.
