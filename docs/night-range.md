# Does a larger neighborhood improve the protein map?

**The extended graph model scored 0.70271, below the original ensemble's 0.70607.** A larger search improved on the [first graph model](night-graph.md). It still missed the [0.72107 goal](night-plan.md).

A graph connects a spot to nearby spots on the same tissue section. We tested whether averaging information over a wider area would help estimate eight protein signals from the same 22 RNA measurements.

## What did the training data choose?

The [plan](night-range-plan.md) expanded the broadest neighborhood from 60 to 160 spots and allowed up to 1,100 training steps. For each held-out donor, we picked five configurations using only sections or quadrants of the other donor. Each configuration averaged three initializations. The code checks the 48 overlapping validation scores against the earlier experiment.

- Two of the ten choices across the two training runs used the wider neighborhood.
- Three choices trained beyond 220 steps. All three stopped at 400. None selected 700 or 1,100.
- The smaller comparison below is a restricted subset of this grid. It differs from the first graph experiment, which also varied dropout and included shorter ranges.

## What happened on the other donor?

| Candidate configurations | Overall | Hold out A+B | Hold out D | Within tiles |
| --- | ---: | ---: | ---: | ---: |
| Up to 60 spots, 220 steps | 0.69808 | 0.69784 | 0.74102 | 0.66201 |
| Up to 160 spots, 220 steps | 0.69654 | 0.69784 | 0.73949 | 0.66097 |
| Up to 60 spots, 1,100 steps | 0.70125 | 0.69784 | 0.74046 | 0.66456 |
| **Up to 160 spots, 1,100 steps** | **0.70271** | **0.69762** | **0.74161** | **0.66502** |
| Original reference | 0.70607 | 0.69675 | 0.73879 | 0.66063 |
| Equal blend of extended graph and reference ranks | 0.70907 | 0.70410 | 0.74470 | 0.66994 |
| Single source-selected configuration | 0.70866 | 0.70494 | 0.73793 | 0.66755 |

Higher median rank correlation is better. To get the overall score, first average each marker across donors and then take the median over markers. This can move differently from both donor medians. The two middle marker scores for the extended graph were CD38 at 0.69646 and CD20 at 0.70896. Both donors are familiar from earlier development.

The [within-tile comparison](search-cognate.md) removes the mean rank inside small spatial tiles. Its improvement in the blend is encouraging but does not replace the primary result. The graph and reference still predict measurements from one fixed image at a time.

## Reproduce

Use the [original data setup](search-links.md). Training on CPU can take several hours. For a restart after interruption, pass `--resume runs/night/range/grid.partial` to reuse complete training configurations from the same run. Once selection finishes, use its `grid.csv` instead. Final models are refit from scratch in either case.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m space_temp.night_range --data data --jobs 3 --out runs/night/range
diff -r results/night/range runs/night/range
```

[Code](../src/space_temp/night_range.py) · [Tests](../tests/test_night_range.py) · [Training grid](../results/night/range/grid.csv) · [Selected models](../results/night/range/choices.csv) · [Summary](../results/night/range/summary.csv) · [Donor medians](../results/night/range/medians.csv) · [Markers](../results/night/range/targets.csv) · [Markers by donor](../results/night/range/donors.csv)
