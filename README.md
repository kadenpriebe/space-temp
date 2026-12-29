# Space-Temp

**What can a model predict about a tissue from its neighboring cells and its molecular history?**

Space-Temp is a research project building on [CONCERT](https://github.com/mims-harvard/CONCERT). The long-term goal is to forecast molecular changes in living tissue and identify which measurements would most improve the forecast.

This first release tests spatial prediction, inference across molecular assays and forecasting in **three separate experiments**. The spatial benchmark reuses CONCERT’s neighborhood module. The full perturbation model and a unified spatiotemporal model remain future work.

## First results

| Experiment | Measurement withheld | Exploratory result |
| --- | --- | --- |
| [Cross-lab transfer](docs/benchmarks.md) | One of seven protein markers across two human tonsil sections | Neighborhood context raised mean Spearman correlation from 0.482 to 0.492. Spatial ridge scored 0.505. |
| [Cross-modal prediction](docs/benchmarks.md#cross-modal-prediction) | Protein signals in one study and mass channels in another | Median correlation was 0.666 for RNA to protein and 0.319 for protein to mass signals using local and neighboring inputs. |
| [Four-hour forecast](docs/temporal.md) | Future Axin2 reporter brightness in mouse intestinal organoids | Averaging three readings matched fitted regression to three decimal places. Both beat carrying the latest reading forward. |

**The biggest uncertainty is normalization.** The external protein matrices were processed before masking. A sensitivity test rescaling only the six visible inputs reduced the spatial neural score to 0.175. The transformation also changes the input distribution. We need a raw-count benchmark before using these scores to make instrument decisions.

## Quick start

Use Python 3.12. CPU execution is sufficient. The test suite uses small synthetic examples and needs no research data.

```sh
git clone https://github.com/kadenpriebe/space-temp.git
cd space-temp
python -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints.txt -e .
python -m unittest discover -s tests -v
```

For a short first run, the organoid example downloads only the tracking records it needs.

```sh
python -m space_temp.temporal.get_tracks --out data/tracks
python -m space_temp.temporal.forecast --data data/tracks --out runs/temporal.csv
```

The spatial experiments download about 220 MB of public data and verify SHA-256 checksums. Results go into local directories under `runs/`. The [reference tables](results/) contain aggregate metrics.

```sh
space-temp-fetch --data data
space-temp-transfer --data data --out runs/transfer
space-temp-transfer --data data --visible-only --out runs/visible-only
space-temp-links --data data --out runs/multimodal
```

## How the studies connect

| Source | Measurements | Use |
| --- | --- | --- |
| [Sprox-seq, GSE304749](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE304749) | RNA and protein proximity at 9,087 spatial spots | Learn within-study RNA to protein relationships and train transfer models |
| [scSpaMet](https://github.com/coskunlab/scSpaMet) | Imaging mass cytometry and mass spectrometry for 31,156 tonsil cells | Learn protein to ion relationships and train transfer models |
| [SpatialGlue, GSE263617](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE263617) | Processed protein measurements at 8,856 spots | Test transfer on a different assay |
| [Kok et al., Zenodo 21320892](https://zenodo.org/records/21320892) | Axin2 reporter traces in three organoid recordings | Test genuine future prediction in a separate biological system |

Each study keeps its own specimens and coordinates. No RNA profile from one lab is assigned to a cell measured by another. No included experiment validates an end-to-end prediction from RNA to metabolites.

## Roadmap

1. Rebuild the external benchmark from raw antibody counts, remove the hidden marker before normalization, and compare methods within matched cell compositions.
2. Hide whole regions and evaluate how much a limited set of new measurements improves reconstruction. Compare model-selected locations with random and evenly spaced locations.
3. Test spatial signaling forecasts on [live NF-κB recordings](https://zenodo.org/records/6858118). Split by experimental chamber and use only observations available at prediction time.

## Attribution

This is an independent project. [NicheDescriptor](src/space_temp/concert_niche.py) comes from [CONCERT at commit 52d6ab5](https://github.com/mims-harvard/CONCERT/blob/52d6ab560361fed2016ad8257a44a6b4a14e427b/models/concert_benchmark/concert_spac.py#L409-L452) and retains its [MIT notice](src/space_temp/LICENSE-CONCERT.txt). The models here are trained from scratch. See the [methods](docs/benchmarks.md) for data and analysis credits. Source data remain with the original providers. No general license has been selected for the original project code.
