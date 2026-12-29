# Refit a candidate and check it against the scorecard

Use this guide to train the models behind the [22 primary comparisons](night-scorecard.md). For the separate experiment about which human cell families to follow, use the [three-slot replay](night-replay.md).

If you only want to check the reported decisions, run `python src/space_temp/night_scorecard.py` from the repository root. That takes no raw research data and uses only Python's standard library.

## Start with a single study

Use the [project environment](../README.md#run-the-experiments). The commands below download the three original organoid movies and refit the first correction. Run them at the root of the experiment branch.

```sh
python -m space_temp.temporal.get_tracks --out data/tracks
python -m space_temp.night_benchmarks --only time
```

The runner checks every generated CSV in that study against the corresponding file in `results/night/`. It keeps the new files in `runs/night/benchmarks/`.

## Choose the question

The names below match the rows of the [scorecard tables](../results/night/scorecard/). Each study may also train its own controls. The graph searches can take hours on CPU. Use `--jobs` to raise the number of workers inside studies that support parallel execution. Other studies use one numerical thread.

| Task | Study names | Data |
| --- | --- | --- |
| Predict protein maps | `rna balance align stack roles graph range consensus` | Spatial assay download |
| Predict brightness | `time sequence reliability curvature relative adapt contrast robust scale support` | Original tracks, plus additional movies for every study except `time` |
| Choose measurement sites | `policy learn boundary pairplan` | Spatial assay download |

For the remaining studies, get the additional inputs needed for your task. The [organoid downloader](night-perturbations.md#reproduce-the-cutoff-audit) checks the source archive before retrieving the selected recordings.

```sh
space-temp-fetch --data data
python -m space_temp.temporal.perturbations --data data/perturbations --out runs/night/perturbations
```

For example, refit three methods with one command.

```sh
python -m space_temp.night_benchmarks --only curvature stack pairplan --reuse-matching
```

## Rebuild all three decisions

After downloading all inputs, omit `--only` to walk through all 22 studies. The runner rebuilds the scorecard from their outputs, then checks its three tables. Expect a substantial CPU run. Use a fresh destination if you want to rerun everything from scratch.

```sh
python -m space_temp.night_benchmarks --jobs 2 --reuse-matching
```

- **Inputs.** Change `--data data` to use another input root. The runner expects the spatial download at that root, the three original recordings in `tracks/` and the additional recordings in `perturbations/` below it. It reads earlier comparison tables and the locked settings in the repository. In particular, the final graph mixture uses the archived training grid, and the range experiment separately rebuilds that grid.
- **Resuming.** With `--reuse-matching` a completed folder is skipped only if its CSV filenames and contents match exactly. The runner reports how many studies it actually fit. Without this option it stops on an existing study directory.
- **Differences.** An incomplete or changed CSV stops the run. Keep that output for inspection and use `--out runs/night/second-check` for a fresh destination. The pinned versions, CPU and numerical libraries can affect the last few digits.

[Runner](../src/space_temp/night_benchmarks.py) · [Tests](../tests/test_night_benchmarks.py) · [Scorecard reader](../src/space_temp/night_scorecard.py)
