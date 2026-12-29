# After measuring five sites, do we need to wait for every new result?

**We found little reason to wait in this replay.** Compared with choosing all ten remaining sites after the first five readings, updating the plan after every reading lowered the tonsil score by 0.00062 and raised the lymph node score by 0.00084. Both fell short of the required 0.002 gain.

## What changed at each step?

The [plan](night-port-plan.md) gave every method a full map of 22 RNA signals, the locations where we wanted protein predictions and 320 candidate sites outside that region. We measured the same five sites first and chose ten more. Every site supplied all seven protein readings. Every plan used the [same predictor](night-budget.md) after its fifteenth reading.

Imagine two hidden spots with nearly identical CD3 estimates. A site that shifts both estimates together may leave the order unchanged. The [ranking rule](night-boundary-plan.md) favors measurements that help tell such spots apart. It sorts the spots into ten groups per protein and looks for the largest expected reduction in uncertainty within groups.

- **Feedback** updates the groups after each new result.
- **Fixed** makes the groups from the [RNA reference](night-paired.md) alone.
- **Frozen after five** updates the groups once, then chooses the last ten sites as a batch.
- **Shuffled** randomly reassigns the measured panels among purchased locations each time it chooses a site. It uses the true locations for prediction.
- **Targeted coverage** tries to reduce uncertainty across the whole hidden region without sorting by protein levels. **General coverage** does this over candidate sites.

## What happened in the hidden regions?

We hid a quarter of each section in one region, then predicted how the spots would rank for each protein. Scores are mean Spearman correlations across seven markers and 128 new masks per section. Each of the two sections per tissue has equal weight. Higher scores are better.

| Rule | External tonsil | External lymph node |
| --- | ---: | ---: |
| RNA reference, zero protein sites | 0.40832 | 0.22604 |
| Random, 15 sites | 0.43907 | 0.21507 |
| General coverage | 0.45031 | 0.22276 |
| Targeted coverage | 0.46056 | 0.22987 |
| Fixed ranking | 0.46951 | 0.22724 |
| Frozen after five | 0.46789 | 0.23031 |
| Shuffled during selection | 0.46595 | 0.23224 |
| **Feedback** | **0.46727** | **0.23115** |

**Tonsil illustrates the importance of the comparison.** Feedback gained 0.01696 against general coverage. The fixed ranking plan did even better with all the sites chosen before any protein readings. It beat feedback in both sections.

**In lymph node, one update captured most of the improvement.** Updating the groups after the first five readings gained 0.00307 over fixed ranking. Further updates added only 0.00084. Shuffling the panels during selection also beat feedback in both sections. All predictions used correctly paired data at the end.

| Feedback minus each planned control | Tonsil | Masks won | Lymph node | Masks won |
| --- | ---: | ---: | ---: | ---: |
| Fixed ranking | −0.00225 | 59 / 128 | +0.00391 | 73 / 128 |
| Frozen after five | −0.00062 | 64 / 128 | +0.00084 | 68 / 128 |
| Shuffled | +0.00132 | 75 / 128 | −0.00108 | 62 / 128 |
| Targeted coverage | +0.00671 | 84 / 128 | +0.00128 | 66 / 128 |

For each tissue, feedback needed to gain at least 0.002 against all four controls and improve in both sections against each. Neither tissue passed. A mask win counts a positive difference after averaging sections. The two approaches often chose similar sites. Feedback and frozen plans shared 7.13 of their ten additional sites on average in tonsil and 7.40 in lymph node.

[Scattered targets](../results/night/port/contrasts.csv) gave feedback small gains over freezing after five, 0.00152 and 0.00120 respectively. These replays revisit familiar specimens. They test one feedback rule and give no measure of the cost or delay of a physical reading.

## Reproduce

Follow the [data setup](night-paired.md#reproduce). The run verifies 24 earlier scores for general coverage, targeted coverage and the zero-site reference. A separate calculation rebuilt the kernels, site utilities and rank forecasts and reversed the order of label retrieval. All eight result tables matched exactly.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -p test_night_port.py
python -m space_temp.night_port --data data --out runs/night/port
diff -r results/night/port runs/night/port
```

[Code](../src/space_temp/night_port.py) · [Tests](../tests/test_night_port.py) · [Decisions](../results/night/port/decisions.csv) · [Scores and overlaps](../results/night/port/summary.csv) · [Contrasts](../results/night/port/contrasts.csv) · [Masks](../results/night/port/masks.csv)

[Section scores](../results/night/port/sections.csv) · [Section contrasts](../results/night/port/section_contrasts.csv) · [Markers](../results/night/port/markers.csv) · [Archived checks](../results/night/port/archive.csv)
