# A larger collection of live developmental recordings

The University of Washington Waterston Lab's [EPIC site](https://epic.gs.washington.edu/genesPage2.html) lists developmental reporters and their recording series. Its [bulk archive](https://epic.gs.washington.edu/bulkacce.html) contains 260 CSV files. A file is a recording, not necessarily an independent embryo. Some entries cover other species or share an experiment. Grouping and exclusions belong to each evaluation.

The data associate lineage names, frame numbers, locations and fluorescence measurements. Different reporter experiments follow different embryos. Aligning cells by lineage across movies cannot create simultaneous measurements of many genes within a single living cell. An interval in frames is not automatically an interval in minutes.

## Verify the source

After [installation](../README.md#run-the-experiments) run this command from the repository root.

```sh
python -m space_temp.night_epic --data data/EPIC-2011.zip
```

The [loader](../src/space_temp/night_epic.py) checks the SHA-256 digest of the 138,041,338-byte ZIP. It leaves a mismatched local file untouched. To use a manually downloaded copy, provide its path with `--data`. The raw archive remains with the original provider.

[Waterston Lab bulk download](https://epic.gs.washington.edu/downloads/zipped_CD_Files.zip) · [Loader tests](../tests/test_night_epic.py)
