# Can RNA alone predict protein maps measured by another lab?

The model sees the entire RNA map and coordinates of a new tissue section. It must order the spots from low to high for each protein without seeing **any** protein readings from that section. This tests what carries across assays when the available measurements change.

**Spatial context helped in both tonsil sections.** Adding three neighborhood averages to the local RNA model raised the combined median rank correlation from 0.289 to 0.363. All seven proteins improved over the local model when averaged across sections. A simple reading of the corresponding transcript still beat the spatial model for CD20 and CD21.

| Input or model | Tonsil A1 | Tonsil D1 | Tonsil combined | Lymph node combined |
| --- | ---: | ---: | ---: | ---: |
| Direct transcript | 0.180 | 0.170 | 0.175 | 0.118 |
| Direct transcript, smoothed | 0.292 | 0.252 | 0.224 | 0.168 |
| Direct transcript, fitted | 0.182 | 0.180 | 0.225 | 0.067 |
| Local RNA | 0.280 | 0.299 | 0.289 | 0.166 |
| Local RNA and four neighbors | 0.324 | 0.343 | 0.335 | 0.205 |
| **Multiscale RNA** | **0.347** | **0.366** | **0.363** | **0.221** |
| Multiscale RNA, omitting matching genes | 0.222 | 0.322 | 0.272 | 0.195 |

The primary margin over the strongest local or direct-transcript control was **+0.07360** combined, **+0.05499** on A1 and **+0.06668** on D1. That meets this experiment’s decision rule. Compared with the stronger four-neighbor alternative, the combined gain was 0.02829. After removing average ranks within small tiles, local and multiscale RNA scored 0.186 and 0.258 on tonsils. The smaller-scale pattern still carries some information.

| Protein | Local transcript alone | Local RNA model | Multiscale RNA model |
| --- | ---: | ---: | ---: |
| CD3 | 0.633 | 0.737 | 0.831 |
| CD4 | 0.120 | 0.312 | 0.380 |
| CD8 | 0.273 | 0.686 | 0.804 |
| CD20 | 0.398 | 0.059 | 0.192 |
| CD21 | 0.161 | 0.069 | 0.078 |
| CD27 | 0.079 | 0.256 | 0.310 |
| PD1 | 0.175 | 0.289 | 0.363 |

These are averages over the two tonsil sections. The CD20 example illustrates how training on an abundance proxy can mislead. A multiscale regression using only MS4A1 scored −0.335, while the MS4A1 transcript rank itself scored +0.398. Different assay chemistry, regional cell mixtures and normalization could all contribute. This test measures spatial ordering in fixed tissue and cannot establish a molecular mechanism or predict later changes.

[Source](../src/space_temp/night_paired.py) · [Source URLs and checksums](../results/night/paired/sources.csv) · [Each marker](../results/night/paired/targets.csv) · [Each section](../results/night/paired/sections.csv) · [Tissue summaries](../results/night/paired/summary.csv)

## Decision rule written before scoring

Train one fixed multiscale ridge regression on [Sprox-seq](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE304749) tonsils. Test on the two [SpatialGlue](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE263617) tonsil sections. The primary test passes if the multiscale median exceeds the strongest of the local ridge and three direct-transcript controls by at least 0.020 on the combined tonsil score, with a positive margin over all four on each section separately. This is a proposed replication threshold for this task. It cannot substitute for the [original within-assay donor test](night-plan.md).

For each section, correlate predicted and measured spot ranks within each of seven proteins using Spearman correlation. Report the median of those seven results. For each tissue, average sections equally within each protein, then take the median across proteins. This can differ from averaging the two section medians. Include both lymph node sections as a separate tissue-shift test. No external data enter model selection. We also correlate the two sets of ranks after removing their respective averages within tiles eight typical spot spacings wide. That diagnostic tests variation within small neighborhoods.

## Inputs and controls

The source contains 9,087 spots over three fresh-frozen sections from two donors. Give A1 and B1 one quarter of the training weight each because they share a donor. Give D1 one half. Normalize RNA by the whole transcriptome total at each source spot. Estimate relative protein abundance from [proximity counts](benchmarks.md#cross-modal-prediction). The external H5AD matrices contain processed RNA and protein measurements from separate libraries. GEO reports RNA library normalization, log transformation and scaling and protein centered log-ratio normalization and scaling. We rank features separately within each section and never interpret these as absolute counts. The released values, detection limits and preprocessing can affect the scores.

Use all 22 RNA inputs for the main test. They are CD3D, CD4, CD8A, MS4A1, CR2, CD27, CD38, PDCD1, CD3E, CD79A, CXCR4, CXCR5, CD19, BCL6, MKI67, AICDA, CD74, CD14, JCHAIN, CD83, IL7R and PTPRC.

| Source protein estimate | CD3 | CD4 | CD8 | CD20 | CD21 | CD27 | PD1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SpatialGlue protein label | CD3E | CD4 | CD8A | MS4A1 | CR2 | CD27 | PDCD1 |
| Corresponding RNA | CD3D + CD3E | CD4 | CD8A | MS4A1 | CR2 | CD27 | PDCD1 |

- **Local** uses the 22 RNA ranks at each spot. **Four neighbors** adds their average among the four nearest other spots.
- **Multiscale** adds three Gaussian-weighted averages to the local ranks. Use up to 59 other spots and widths 0.69, 1.45 and 2.75 times the section's median nearest-neighbor distance. Every ridge fit targets within-section ranks and uses penalty 0.005.
- **Direct transcript controls** predict each protein with only its corresponding RNA. Compare local ranks, a simple average of local ranks and all three spatial means, and a source-trained multiscale ridge restricted to those transcripts. Average the two subunits for CD3 in the two simple controls.
- **Omit matching genes** removes all eight corresponding RNA columns at every scale. This leaves the original assay normalization intact. It tests whether the remaining 14 features carry information. That signal may reflect anatomy, cell type mixtures or technical variation.

## What is actually independent?

[The previous protein experiment](search-transfer.md) already examined the two tonsil target matrices. Here we give the model only RNA and locations, with a fixed training rule across assays. Repeated section names such as A1 do not connect samples across studies. The tonsil donor relationship in the external release is unknown. [Long and colleagues](https://doi.org/10.1038/s41592-024-02316-4) describe the lymph node sections as sequential. Neither pair supports a claim of two independent new donors.

| Section | RNA accession | Protein accession | Spots |
| --- | --- | --- | ---: |
| A1_TNSL | GSM8195495 | GSM8195499 | 4,337 |
| D1_TNSL | GSM8195497 | GSM8195501 | 4,519 |
| A1_LN | GSM8195494 | GSM8195498 | 3,484 |
| D1_LN | GSM8195496 | GSM8195500 | 3,359 |

Use matching spot barcodes within each section and verify that spatial coordinates agree exactly after alignment. Keep every section separate. No label or coordinate links cross studies.

## Reproduce

After [installation](../README.md#run-the-experiments) run the following commands. The loader retrieves only the source archive and eight paired H5ADs, about 1.33 GB in total. Existing files are verified before reuse.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_paired --fetch --data data --out runs/night/paired
```
