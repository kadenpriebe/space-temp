# Freezing a live movie to RNA forecast

Can the first 17 readings from one living cell tell us which RNA levels will be relatively high later? We used matched live fluorescence and terminal RNA measurements from [Lane et al.](https://pubmed.ncbi.nlm.nih.gov/28396000/) and fixed [the evaluation rules](https://github.com/kadenpriebe/space-temp/commit/60fb221c3eed77b4be52e40d363adc80fbeada60) before training.

## Inputs and targets

The three [GSE94383 files](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE94383) are checked by checksum. We join 823 measured cells by exact identifier. Only 197 cells supply training RNA. The loader reads the expression header to verify every key and projects the expression table onto those 197 columns. We release forecasts as checksums, without publishing individual cell readouts.

| Split | Terminal time | Technical ID prefixes | Cells | Expression used here |
| --- | ---: | --- | ---: | --- |
| Development | 150 minutes | 1, 2, 3, 4 | 197 | Fit and select |
| Primary | 150 minutes | 5, 6, 8, 10 | 171 | Reserved |
| Later | 300 minutes | 9, 10 | 68 | Reserved |

The other time groups and 300-minute cells with a development prefix are excluded. Prefix 10 occurs in both evaluation sets. ID prefixes are technical groupings. We cannot infer independent biological replicates from them.

The [plan](night-transcript-plan.md) explains why even the current reading uses the first 17 readings to reconstruct its scale. These models compare **different summaries of a recorded trace**. They cannot estimate the value of collecting a single, uncalibrated image.

## Fixed implementation

- Convert RNA values to within-prefix ranks. Average tied ranks and scale each target to zero mean and unit root mean square within its prefix. A constant gets all zeros.
- Weight training prefixes equally and cells equally inside each prefix. Use these weights to standardize features and fit kernel ridge regression. Divide the linear kernel and the squared distances by feature count. Add a Gaussian kernel with exponent equal to minus half this scaled distance. Average the forecasts for the three fixed penalties. The summary's half means use the first eight and last eight readings, omitting the midpoint.
- Each development prefix takes a turn as the validation set. Of 21,383 transcripts, 8,114 passed the detection and variation rules on development cells. The 100 selected using both methods and the 100 most frequently detected share just three genes. Ties in detection are resolved alphabetically. Selection favors genes that happened to validate well. Their development scores are optimistic.
- Freeze seven methods for six test groups. The [42 fingerprints](../results/night/transcript/forecasts.csv) cover every eligible transcript, before restricting to either [100-gene panel](../results/night/transcript/panels.csv). Each hashes the ordered test IDs and the row-major forecast matrix rounded to six decimals as little-endian integers in millionths. A separate hash binds gene order.

## Reproduce

Run from the repository root with the project installed. Raw data stay in the local data directory.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m space_temp.night_transcript
diff -r results/night/transcript runs/night/transcript
python -m unittest discover -s tests -p test_night_transcript.py
```

[Loader and forecaster](../src/space_temp/night_transcript.py) · [Leakage and alignment checks](../tests/test_night_transcript.py)
