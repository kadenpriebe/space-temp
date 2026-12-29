# Spatial and multimodal benchmarks

## Cross-lab transfer

For each of seven markers, hide its entire map in a tissue section. Use the other six maps to predict the relative ordering of locations by hidden signal. Output is a unitless within-image rank. This is spatial imputation. Neither spatial intervention effects nor future change are evaluated here.

### Input studies

- **Tay group, Sprox-seq.** [GSE304749](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE304749) provides 3,218, 3,204 and 2,665 spots from sections A1, B1 and D1. A1 and B1 come from one donor. D1 comes from a second. Match spot barcodes only within a section. Follow the [authors’ code](https://github.com/jjxia955/Spatial-Prox-seq/tree/main/paper_code) for probe-name corrections. Sum both probe orientations to estimate abundance from proximity ligation counts. Remove every pair involving the hidden marker from the input features before aggregation. Use those pairs only to construct the output. The signal is an abundance proxy rather than an independent protein assay.
- **Hu and Coskun, scSpaMet.** Use the [unscaled FCS files](https://github.com/coskunlab/scSpaMet/tree/main/notebooks/fcs_unscaled) from the [study](https://doi.org/10.1038/s41467-023-43917-5). Donors A and E contribute five and six fields. Pool 31,156 cells into nonoverlapping squares of width 50 in native image coordinates. Require at least five cells per square. This reduces a resolution mismatch, but the bins do not have identical geometry to spatial transcriptomic spots.
- **SpatialGlue.** Evaluate on both tonsil protein matrices from [GSE263617](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE263617), GSM8195499 and GSM8195501. The two sections contain 4,337 and 4,519 spots. Their donor relationship is unconfirmed. Section letters have no link to the Tay study. Neither section contributes training examples. The data were examined during exploratory analysis, so these results need independent confirmation.

The input checksums are included with the Python package. All downloads come from the original repositories. Consult the source releases for usage terms. Different antibody reagents, subunits and platforms can change the apparent relationships. The analysis uses the following approximate mapping.

| Panel | CD3 | CD4 | CD8 | CD20 | CD21 | CD27 | PD1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| External label | CD3E | CD4 | CD8A | MS4A1 | CR2 | CD27 | PDCD1 |

### Models and splits

The [CONCERT repository](https://github.com/mims-harvard/CONCERT) provides the NicheDescriptor class. We used the original module with six observed ranks instead of learned RNA cell representations and a single continuous output. The rest of the CONCERT model, its perturbation labels, Gaussian process, checkpoints and count likelihood are outside this benchmark. The original [source](https://github.com/mims-harvard/CONCERT/blob/52d6ab560361fed2016ad8257a44a6b4a14e427b/models/concert_benchmark/concert_spac.py#L409-L452) and [license](../src/space_temp/LICENSE-CONCERT.txt) are credited in the package.

1. Rank each input channel separately within each image. Coordinates are divided by the image’s median nearest-neighbor distance. Every field has its own graph. At inference, the observed marker maps are available across the test image.
2. Summarize four neighbors with weights proportional to 1 / (1 + squared distance). Cache the weighted mean of each feature. Because the input projection is affine the mean can be projected after pooling. Every run compares the cached and upstream forward paths within tolerance.
3. Fit separate regressions for each hidden marker. Equalize total weights across laboratories, donors and their fields. The local network receives the observed center twice. The shuffled control receives neighbor summaries permuted within image. The spatial network receives the real summaries. The three networks have identical parameter counts.
4. Train with 16 hidden units, squared error and AdamW at a learning rate of 0.01 for 60 steps. Average predictions over seeds 11, 22 and 33. Ridge regression uses the same features and sample weights with a fixed 0.005 penalty. Both are CPU experiments.
5. Compute Spearman correlation for each marker and test section. Average equally over the 14 marker-section combinations. This is neither a percentage of correct predictions nor an estimate of performance across 8,856 independent specimens.

### Why include a second preprocessing test?

The external H5AD files supply a processed matrix. The first run hides a channel **after** upstream normalization. A shared denominator can carry information about the hidden channel into the inputs.

The visible-only sensitivity analysis uses the stored means and standard deviations to undo apparent z-scoring, applies expm1, clips numerical residue below 0.000001 and divides each visible signal by the sum of the six visible signals. This cancels a common multiplicative factor if present. The targets and training inputs are unchanged. Both the potential leakage and the shift in input scale may affect performance. The procedure cannot reconstruct true raw counts or isolate the cause of the drop.

| Joint model | [Processed external matrix](../results/transfer/) | [Visible-only rescaling](../results/visible-only/) |
| --- | ---: | ---: |
| Neighborhood module, local only | 0.482 | 0.172 |
| Neighborhood module, shuffled | 0.481 | 0.163 |
| Neighborhood module, spatial | 0.492 | 0.175 |
| Ridge, local only | 0.496 | 0.171 |
| Ridge, spatial | 0.505 | 0.174 |

The small gain from location is less consequential than the choice of preprocessing in this comparison. The next evaluation should reconstruct counts using only allowed input channels and test on a new cohort before selecting a model.

## Cross-modal prediction

The [multimodal script](../src/space_temp/links.py) fits each observed pair independently. For Sprox-seq, 22 RNA features normalized by total RNA predict eight relative protein proxies. For scSpaMet, eight proteins predict 189 processed mass channels. CD38 is the additional protein in these two within-assay experiments. The study designs do not identify an RNA-to-ion relationship end to end.

Hold out an entire donor at a time within each study. Training images receive equal weight. Compare the strongest individual input chosen on training data with local ridge and ridge enriched by four neighboring locations. Compute Spearman correlation per image, average images within donor and then average donors, and take the median across output channels.

| Task | Best single feature chosen on training data | Local ridge | Spatial ridge |
| --- | ---: | ---: | ---: |
| RNA to protein proxy | 0.491 | 0.621 | 0.666 |
| Protein to ion channel | 0.228 | 0.309 | 0.319 |

See [per-image and per-donor results](../results/multimodal/). Ion signals can include fragments and technically driven differences. They do not represent 189 individually identified metabolites. Broad anatomical composition can explain correlations without any direct biochemical interaction. Both studies have only two donors.
