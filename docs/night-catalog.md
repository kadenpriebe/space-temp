# Which reporters can we test without training on them?

The [held-out reporter challenge](night-atlas-plan.md) asks a simple question. If we learn to forecast several fluorescence reporters in embryos, can that rule predict the future brightness of an unfamiliar one?

**We reserved 30 genes, 45 recordings and 8,190 eligible nuclear tracks before examining their later brightness.** These are recordings of individually tagged reporters, not 30 genes measured together. A gene appears in only one of development or evaluation. The data all come from a single archive.

## From the archive to a split

We used the [verified EPIC archive](night-epic.md) and the [Waterston Lab experiment catalogue](https://epic.gs.washington.edu/). The [metadata snapshot](../results/night/catalog/metadata.csv) contains the series, assayed gene, type of construct, treatment, recording date, strain and transcript from those pages. To inspect a record, replace the series in [this experiment URL](https://epic.gs.washington.edu/expts/20081007_F47H4_1_14_L1.html) with its movie name. The metadata snapshot is the input for reproduction. No laboratory protocol, raw image or cell table is republished.

| After reserving pha-4 and AF16 filenames | Movies |
| --- | ---: |
| Candidate records | 240 |
| No matching catalogue record | 1 |
| No reporter gene, red-channel controls | 7 |
| Never reached 200 named nuclei in the table | 22 |
| Shared strain or acquisition date with evaluation | 12 |
| Development | 153 |
| Held out | 45 |

One experiment page was unavailable for `011505_end1red_bright`. We removed a trailing single-letter isoform suffix after a dot and merged one alias pair. [F47H4.1](https://epic.gs.washington.edu/expts/20081007_F47H4_1_14_L1.html) and [lsy-27](https://epic.gs.washington.edu/expts/20081007_F47H4_1_14_L2.html) have the same transcript and strain. Both names mapped to development before merging. No other normalized transcript identifier or strain in the snapshot mapped to multiple gene names. No exact duplicate five-frame measurement tables were found. A name check cannot exclude every alias or related strain.

We block a recording if its catalogue date or eight-digit filename prefix matches **either** date field in the comparison group. We also block the same strain. Apply these checks again within each validation split.

| Split | Training genes | Training movies | Validation or test genes | Validation or test movies |
| --- | ---: | ---: | ---: | ---: |
| Validation 0 | 58 | 88 | 24 | 57 |
| Validation 1 | 65 | 117 | 18 | 26 |
| Validation 2 | 63 | 114 | 19 | 33 |
| Validation 3 | 57 | 103 | 24 | 37 |
| Final | 85 | 153 | 30 | 45 |

The four validation sets together contain 27,769 forecastable tracks. The held-out set has 40 promoter-fusion recordings and five protein-fusion recordings. The final number of comparable tracks will depend on how many names persist for the next four frames.

## What counts as a reading?

For each recording we use only cell names and frame indices to find the first frame with 200 nuclei. We require five consecutive readings up to and including this point. Future signal fields are excluded before parsing. Signal is centered by the cutoff median and divided by the cutoff interquartile range. Inputs use the inverse hyperbolic sine to compress extreme readings while preserving their sign. The model also has each signal's rank, a broad lineage category from the name, standardized position, distance from the center and size. The spatial versions summarize the brightness and distances of the nearest four and twelve other nuclei.

All nuclei in each frame are available as context even if they lack a complete history. The positions are normalized to each embryo frame. An apparent neighbor in this representation need not touch the cell physically. Names come from curated tracks and can encode information gained through retrospective editing. Forecasts assume tracking is available.

## Reproduce

```sh
python -m space_temp.night_atlas --data data/EPIC-2011.zip --out runs/night/catalog
```

[Code](../src/space_temp/night_atlas.py) · [Tests](../tests/test_night_atlas.py) · [Per-movie decisions](../results/night/catalog/roster.csv) · [Validation groups](../results/night/catalog/splits.csv)
