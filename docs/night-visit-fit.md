# Choose visit times before scoring the second date

The [scheduling plan](night-visit-plan.md) asks which reporter images to keep from a dense movie. At hour 24 we used four training fields with 410 eligible cells and 263 scored cells. Each schedule includes the current image. A cell's earlier SMAD4 ratios follow its recorded ancestors.

| Total visits | Chosen hours | Selection score | Nested score | Nested even spacing |
| ---: | --- | ---: | ---: | ---: |
| 2 | 20, 24 | 0.293 | 0.277 | 0.139 |
| 3 | 14, 20, 24 | 0.330 | 0.302 | 0.205 |
| 4 | 14, 16, 20, 24 | 0.343 | 0.308 | 0.251 |
| **5** | **2, 14, 16, 20, 24** | **0.350** | **0.303** | **0.215** |

The selection score averages four validation fields and three markers. We tried 793 schedules. The nested check repeats the search on three training fields, then scores the fourth. The chosen five-visit pattern changed in three of the four rotations. All four included hours 20 and 24. The mean nested score for the dense Ordered model was 0.337. The shared fitting rule was already fixed using the training date in the earlier horizon study.

The sparse model joins earlier measurements by straight lines. Outside those earlier times, it holds the nearest earlier reading constant. It computes a mean and four quarter means on the ten-minute grid. The model also sees the actual current image separately. For missing readings the imputation uses only other eligible observations of that visit in that field.

For the 288 test cells eligible at hour 24, four of the 1,152 scheduled earlier measurements were missing, affecting three cells. A second eligibility check relies on earlier tracking coverage and the current reporter. We erased all unselected earlier reporter values and verified that this second roster and its five-visit input features stayed identical. Ordinary tracking remains dense in every arm.

## Reproduce

After [installation](../README.md#run-the-experiments), run from the repository root. The [loader](night-teague.md) verifies the two public data files. This step does not resolve the second date's endpoint labels.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_visit --data data/teague --out runs/night/visit
diff -r results/night/visit runs/night/visit
python -m unittest discover -s tests -p 'test_night_visit.py'
```

[Code](../src/space_temp/night_visit.py) · [All training candidates](../results/night/visit/validation.csv) · [Nested validation](../results/night/visit/nested.csv) · [All times](../results/night/visit/schedules.csv) · [Coverage](../results/night/visit/coverage.csv) · [Frozen forecast fingerprints](../results/night/visit/predictions.csv)
