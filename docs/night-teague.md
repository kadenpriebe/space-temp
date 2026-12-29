# Match a live cell to its later protein measurements

**Does a cell’s recent signaling history tell us more about its final protein levels than the latest image alone?** [Teague et al.](https://doi.org/10.1038/s41467-024-45719-9) tracked human pluripotent stem cells and then stained the same fields for several proteins. They found that the time integral of BMP signaling was informative about fate. These data let us compare short histories with snapshots on a different recording date.

The live signal is the ratio of nuclear to cytoplasmic SMAD4 fluorescence. The three shared endpoints are nuclear immunofluorescence intensities for **ISL1, SOX2 and NANOG**. They are separate measurements taken after fixation. This audit checks the pairing and counts eligible cells. It fits no prediction model.

## What was available at prediction time?

Each recording has one frame every ten minutes. We stop six frames before the last live image. That leaves **one hour of unseen live imaging** before fixation. The exact time from the last image to fixation is unspecified.

| Recording | Fields | Two-hour input frames | Last live frame | Eligible cells |
| --- | ---: | ---: | ---: | ---: |
| Aug 27, 2021 · training | 4 | 236 to 248 | 254 | 1,509 |
| Sep 28, 2022 · testing | 6 | 238 to 250 | 256 | 656 |

- Use **13 consecutive observations** of the same cell, including the current one. Require finite SMAD4 at every step. Reject skipped frames, merges and divisions within the window. The four-hour option uses 25 observations.
- Construct the graph through the cutoff before checking whether any link branches. Even a daughter that appears later cannot affect eligibility. Keep every nucleus visible in each input frame for neighborhood summaries, including those without their own complete history.
- Use the measured per-frame values in the authors’ tracking objects. Their [trajectory-cleaning code](https://github.com/idse/BMPintegral/blob/a1e30191aec6373194c8609f1a342915e8c8c773/live_fixed_analysis/cleanHistory_v2.m) uses whole-track statistics and interpolation. Those cleaned histories could carry information from later frames. The original tracking itself was retrospective, so this audit cannot establish performance with live online tracking.

## Which endpoints can be scored?

Only after establishing the forecast roster do we follow each cell for six more frames. Require one uninterrupted, unbranched trajectory and exactly one registered fixed nucleus. A daughter’s reading never substitutes for the parent’s.

| Recording | History | Eligible at cutoff | In stored histories and uniquely registered | All uniquely registered matches |
| --- | ---: | ---: | ---: | ---: |
| 2021 | 2 hours | 1,509 | 310 | 1,327 |
| 2022 | 2 hours | 656 | 249 | 554 |
| 2021 | 4 hours | 1,241 | 262 | 1,095 |
| 2022 | 4 hours | 468 | 192 | 405 |

The last two columns overlap. The default **history** roster requires an entry in the authors’ saved histories, which trace back to frame one. This condition selects a subset of the eligible cells. The wider **registered** roster includes all unique registration matches meeting the same short-window and follow-up requirements. It helps test how much the result depends on membership in the stored histories. These additional matches do not carry the same history verification information.

For example, of 656 test cells with two hours of observations, 47 branched, 40 had interrupted tracks and 15 lacked a registration. The remaining 554 had unique matches, including 305 outside the stored histories. Among the 249 in the stored histories, 102 carry the authors’ verification flag. All losses remain in the output with missing targets.

We checked all 417 stored histories in 2021 and 369 in 2022 against the measured SMAD4 and XY data, graph links, terminal identifiers, fixed labels and full marker vectors. This verifies agreement with the archived assignments. Biological tracking errors or registration errors could remain.

## How independent are the fields?

The four training fields each represent a different density and BMP4 condition. Their archive labels in field order are `30k,50ng/mL`, `30k,5ng/mL`, `15k,5ng/mL` and `15k,50ng/mL`. The test recording contains only the first condition. Its [analysis script](https://github.com/idse/BMPintegral/blob/a1e30191aec6373194c8609f1a342915e8c8c773/figures/single_cell_history_analysis/analyzeSingleCellHistories.m#L79-L85) groups fields 1 to 3 in the first well and 4 to 6 in the second. Training well IDs denote field and condition groups. This gives only two dates in one study and two test wells. Coordinate units are left as recorded. Field sizes and imaging geometry differ across dates.

## Reproduce or reuse

Run the following from the repository root with the project installed.

```sh
python -m space_temp.night_teague --data data/teague --out runs/night/teague
diff -r results/night/teague runs/night/teague
```

The loader downloads the pinned [2021](https://github.com/idse/BMPintegral/blob/a1e30191aec6373194c8609f1a342915e8c8c773/figures/single_cell_history_analysis/data/210827_lt_withhistories.mat) and [2022](https://github.com/idse/BMPintegral/blob/a1e30191aec6373194c8609f1a342915e8c8c773/figures/single_cell_history_analysis/data/220928_lt_withhistories.mat) MATLAB objects, about 65 MB total, and checks exact sizes and SHA-256. Verified copies work offline. The [source repository](https://github.com/idse/BMPintegral/tree/a1e30191aec6373194c8609f1a342915e8c8c773) lists [GPL-3.0](https://github.com/idse/BMPintegral/blob/a1e30191aec6373194c8609f1a342915e8c8c773/LICENSE). This project publishes aggregate counts and input fingerprints. The authors’ [matching script](https://github.com/idse/BMPintegral/blob/a1e30191aec6373194c8609f1a342915e8c8c773/live_fixed_analysis/analyze_live_vs_fixed.m#L63-L105) and [lineage traversal](https://github.com/idse/BMPintegral/blob/a1e30191aec6373194c8609f1a342915e8c8c773/live_fixed_analysis/graphSignalingHistories.m) document how live and fixed cells correspond.

```python
from space_temp import night_teague as t

train = t.prefixes(t.DEFAULT, t.TRAIN, hours=2)
labels = t.resolve(t.DEFAULT, train)
test = t.prefixes(t.DEFAULT, t.TEST, hours=2)
# Freeze predictions for every test row before resolving its endpoints.
```

Each source object contains both live and fixed data. SciPy unpacks the object in memory. The public input functions expose only the chosen live frames, with no registration, verification or follow-up information.

| Interface | Contents |
| --- | --- |
| `w.x`, `w.smad4`, `w.h2b`, `w.xy` | For a window `w`, arrays by cell and time. The last axis of `x` follows `t.FEATURES`, including nuclear H2B, shape and position. |
| `w.all_cells[k]` | All nuclei in frame `w.frames[k]`. Row `w.cell_ids[i, k] - 1` is the observation of forecast cell `i`. Frame and cell IDs start at one. |
| `w.movie`, `w.ids` | Field identifier and cutoff cell IDs. Use both to identify a forecast. |
| `t.graphs(folder, date, cutoff=None)` | All raw live frames from frame one to the cutoff or earlier. Edges use zero-based indices into the graph’s `frame` and `cell_id` arrays. |
| `t.resolve(folder, windows, roster="history")` | Rechecks the ordered inputs, then returns `y` in `t.MARKERS` order, `status` and `verified` for each window. Use `roster="registered"` for the wider sensitivity analysis. |

[Input fingerprints](../results/night/teague/prefix.csv) · [Field counts](../results/night/teague/pairs.csv) · [Date totals](../results/night/teague/summary.csv) · [Loader](../src/space_temp/night_teague.py) · [Tests](../tests/test_night_teague.py)
