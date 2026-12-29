# Would we still choose spaced images if every family member mattered?

**Four of the eight hits from spaced imaging came from families with incomplete follow-up.** When we required a result for every eligible member, spaced imaging found four useful families in 18 slots, versus three for the late burst and three for the current image. In the first well the spaced model went from two hits to zero.

This is a **post hoc** check of the [Burst comparison](night-burst.md). We used the same models and [frozen choices](night-burst-fit.md) of three families per field in six fields. We kept every slot, including those with missing results. There was no new selection or training decision.

## What counts as a family result?

Imagine two cells at hour 24 that share an ancestor. Later we find a strong ISL1 stain in descendants of the first cell but cannot link any stained nucleus to the second. The [original rule](night-slots-plan.md) uses the first cell’s result. The additional rule requires **at least one registered descendant for each eligible cell at hour 24** before the family can score a hit. Some individual descendants can still be missing.

Of 146 eligible families, 69 had results for every eligible member, 48 had results for some members and 29 had none. A family counts as a hit if its average ISL1 rank reaches 0.75 in its field and it meets the specified follow-up rule. The rank is relative to other stained cells in that field.

| Measurements given to the model | Slots | No result | Partial result | Complete result | Original hits | Hits requiring complete results |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current image | 18 | 3 | 6 | 9 | 4 | 3 |
| Five images in the last 40 minutes | 18 | 4 | 5 | 9 | 4 | 3 |
| Five images across the day | 18 | 1 | 7 | 10 | **8** | **4** |

These models all receive ordinary tracking and current neighborhood measurements. The two five-image models take the earlier readings directly. The [tables](../results/night/members/summary.csv) also include the two alternatives that interpolate between readings.

| Hits requiring complete results | Well 1 / 9 | Well 2 / 9 |
| --- | ---: | ---: |
| Current image | 1 | 2 |
| Late burst | 1 | 2 |
| Spaced images | 0 | 4 |

Completeness and continuity ask different questions. Completeness requires a result from every eligible member. Continuity requires a path without skipped frames from an hour 24 cell to a stained descendant. Requiring both left one useful slot for each of the three models.

## Does the way we average matter?

- **Pooling descendants.** Originally we averaged descendant ranks within each hour 24 cell and gave each measured cell an equal vote. Pooling all registered descendants gives cells with more measured descendants more weight. With the original follow-up rule, the results stayed at eight, four and four hits for Spaced, Burst and Current.
- **Scaling ranks.** For a field with N registered terminal cells, dividing ranks by N + 1 instead of N makes the same 0.75 cutoff slightly stricter. Spaced retained eight hits. Burst and Current each dropped to three.
- **Unknown members.** For partially observed families, suppose each missing member could have a relative rank anywhere from zero to one. Keep families with no result at zero hits. The [possible gain](../results/night/members/comparisons.csv) from Spaced then ranges from zero to five hits over either comparator. A family selected by both methods has the same unknown result on each side, so it cancels out. This range describes which outcomes are possible under that assumption.

The payoff depends on the application. A lab that needs to characterize both branches of a family could get much less from spaced readings than one that only needs a measurable signal from one branch. These checks reuse two wells on one test date. They cannot establish how often prospective tracking would succeed.

## Reproduce

Follow the [Burst setup](night-burst-fit.md#reproduce). The program checks the forecast and selection fingerprints before resolving test endpoints, then verifies the earlier field counts for all five methods.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m space_temp.night_members --data data/teague
diff -r results/night/members runs/night/members
python -m unittest discover -s tests -p "test_night_members.py"
```

[Code](../src/space_temp/night_members.py) · [Tests](../tests/test_night_members.py) · [All eligible families](../results/night/members/coverage.csv) · [Selected families by field](../results/night/members/fields.csv)
