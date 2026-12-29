# Is measuring closer to a hidden region enough?

**Choosing sites for a known region helped at 15 readings in all three datasets.** On the original tonsil maps, randomly moving sites to similar distances from the region preserved most of the improvement. On both external tissues, more of the gain depended on which sites we chose. That result weakened when we matched distances more tightly.

## What does a matched plan keep?

Both plans see an RNA map of the whole section. We hide proteins in a region covering a quarter of it, then measure proteins at 15 of 320 candidate sites outside. **General** plans for the candidate pool. **Targeted** plans for the hidden region. All sites are chosen before any protein measurements.

Keep the five shared starts. Sort the 315 other candidates by distance to the nearest hidden spot and group them in nines. Shuffle each plan’s ten additional choices within those groups. The number of choices per group stays the same. We use the same shuffle for both plans and average four shuffles per mask.

The [plan](night-distance-plan.md) keeps the [earlier predictors](night-budget.md). Sprox uses location and RNA similarity equally to select sites. Both external tissues use RNA similarity. Score mean Spearman correlation across markers in the hidden region on 128 new masks per section. Average sections within donor for Sprox, then weight both donors or both external sections equally.

## What survived the shuffle?

The **gain** is Targeted minus General. In external tonsil the shuffle lowered the targeted score by 0.01941. It also lowered the general score by 0.01344. That leaves an **extra loss** of 0.00597 for the targeted plan, the difference between the original and shuffled gains.

| Study | General | Targeted | Gain | Shuffled gain | Extra loss | Masks with extra loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sprox-seq tonsil | 0.71840 | 0.72733 | +0.00892 | +0.00731 | +0.00161 | 81 / 128 |
| External tonsil | 0.45167 | 0.46122 | +0.00955 | +0.00357 | +0.00597 | 79 / 128 |
| External lymph node | 0.21215 | 0.21512 | +0.00297 | −0.00002 | +0.00299 | 69 / 128 |

We [required](../results/night/distance/decisions.csv) three differences to reach 0.002 overall and stay positive in both donors or both sections. The gain and the loss from shuffling targeted sites cleared that bar everywhere. The extra loss cleared it only on the external tissues. Differences use unrounded scores.

## Would a different match change the answer?

Each entry is the extra loss. The first column repeats the main test. RNA matching groups sites by average squared similarity to the hidden spots. Joint matching groups by distance first, then by RNA, allowing larger distance changes.

| Study | Distance, groups of 9 | Distance, groups of 3 | RNA, groups of 9 | Joint |
| --- | ---: | ---: | ---: | ---: |
| Sprox-seq tonsil | +0.00161 | +0.00149 | +0.00731 | +0.00422 |
| External tonsil | +0.00597 | +0.00306 | +0.00595 | +0.00561 |
| External lymph node | +0.00299 | +0.00094 | +0.00498 | +0.00465 |

**None would pass with groups of three.** External tonsil averaged 0.00306 but one section fell to −0.00093. The other two averages missed. Narrower matching cuts the average absolute change in distance from 0.20–0.41 typical spot spacings to 0.06–0.12. It also keeps more of the original ten targeted sites. Overlap rose from 4.90 to 6.35 on Sprox, 1.47 to 3.55 on external tonsil and 1.39 to 3.53 on lymph node. Either change could shrink the difference.

Even when only position guided site selection, targeting gained 0.00848, 0.01139 and 0.00247 respectively over general placement. Every predictor still used full RNA. Matching leaves coverage around the boundary free to change. These fixed plans on seven familiar sections cannot establish the value of buying RNA, the need for feedback or a benefit in new donors.

## Reproduce

Follow the [source setup](../README.md#run-the-experiments) and [external data setup](night-paired.md#reproduce). We replayed the 128 earlier regional masks on every section. All 12 [archived checks](../results/night/distance/archive.csv) reproduce the earlier 15-site scores and mean distances to the last published digit. A second run changed the order and batching of protein retrieval. All nine tables matched exactly.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -p test_night_distance.py
python -m space_temp.night_distance --data data --out runs/night/distance
diff -r results/night/distance runs/night/distance
```

[Code](../src/space_temp/night_distance.py) · [Tests](../tests/test_night_distance.py) · [Decisions](../results/night/distance/decisions.csv) · [Primary masks](../results/night/distance/masks.csv) · [All comparisons](../results/night/distance/contrasts.csv) · [Individual comparisons](../results/night/distance/donor_contrasts.csv)

[Target distances and overlap](../results/night/distance/summary.csv) · [Donor means](../results/night/distance/donors.csv) · [Section means](../results/night/distance/sections.csv) · [Markers](../results/night/distance/markers.csv)
