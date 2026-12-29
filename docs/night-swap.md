# Can a nearby cell lend us its signaling history?

**Keeping each cell’s own earlier SMAD4 signal helped predict its descendants’ final protein levels.** At hour 24, the model scored 0.370 with the cell’s own history and 0.160 with the history of a nearby cell from another starting family. When we kept just the half of cells with the closest matches, the gap shrank from 0.211 to 0.087.

These are [human stem cells recorded by Teague and colleagues](night-teague.md). The model learned from one recording date and predicted a second date, with almost 18 hours of live imaging still to go. We reused two test wells whose outcomes we had already studied. We [planned the comparison](night-swap-plan.md) and [published the assignments and prediction fingerprints](https://github.com/kadenpriebe/space-temp/commit/1b1fa618a9a9008bdca3eced252f7c726aaae119) before scoring these swaps.

## What did we change?

Imagine two nearby cells with similar current SMAD4 signaling and similar movement and appearance. Keep everything we know about the first cell from ordinary tracking and the current image. Replace only its five earlier SMAD4 summary features with the second cell’s. Can the model still tell which cells’ descendants will have more ISL1, SOX2 and NANOG after fixation?

We made one forecast per eligible cell for each protein. Each target is the average rank of that cell’s registered descendants in its field. Of 288 cells eligible at hour 24, 193 had usable measurements from 367 descendants. Scores are Spearman rank correlations within each field and protein. We average fields within wells, then weight the two wells and three proteins equally. Higher is better.

| Earlier SMAD4 input | Dense readings | Five visits |
| --- | ---: | ---: |
| None, tracking and current image only | 0.290 | 0.290 |
| **Cell’s own history** | **0.370** | **0.385** |
| Nearby cell matched on tracking and current signal | 0.160 | 0.196 |
| Original match on three features | 0.154 | 0.159 |
| Random donor, median across 99 assignments | 0.005 | 0.062 |
| Random donor, 5th to 95th percentile | −0.090 to 0.102 | −0.052 to 0.160 |

Dense readings use the observed history over the day. The [five visits](night-visit.md) were at hours 2, 14, 16, 20 and 24. Both models include the current image. The same fitted model received each version of its earlier inputs. A donor always came from the same field and a different starting family. No donor supplied more than one history in an assignment.

**Two comparisons matter.** Dense history gained 0.080 over using only the current signal and 0.211 over borrowing a nearby history. The larger gap includes the harm from supplying a mismatched history. It would overstate the gain from adding measurements to a current-only forecast.

## How much depended on which cells we compared?

| Scored group | Units | Current | Dense, own | Dense, local donor | Five, own | Five, local donor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Well 1 | 150 | 0.337 | 0.486 | 0.370 | 0.493 | 0.412 |
| Well 2 | 43 | 0.244 | 0.255 | −0.050 | 0.277 | −0.020 |
| Equal weight per starting family | 117 | 0.220 | 0.355 | 0.124 | 0.414 | 0.095 |
| Closer half in each field | 106 | 0.317 | 0.361 | 0.274 | 0.373 | 0.324 |
| Continuous follow-up, original targets | 108 | 0.182 | 0.356 | −0.001 | 0.230 | 0.061 |
| Continuous follow-up, only uninterrupted paths | 108 | 0.156 | 0.332 | −0.042 | 0.222 | 0.022 |

Both models passed the [planned tests](../results/night/swap/decisions.csv). On all scored cells the gains over Current exceeded 0.030 and the gains over borrowing from a nearby cell exceeded 0.020. Both comparisons favored the cell’s own history in each well and for each marker. Both gains stayed positive on average in all three planned subgroup checks and after [omitting each field](../results/night/swap/omissions.csv) in turn.

**The second well deserves caution.** Dense history gained only 0.012 over Current in that well. In its closer half both models lost to Current, by 0.093 and 0.102. With continuous follow-up, one field had only five cells. The five-visit model trailed its local swap by 0.004 in well 1 on that stricter target. Averages across wells conceal this variation.

## What can Space-Temp take from this?

Preserving the link between a cell and its earlier signal is worth testing in new wells. Even the [local matches](night-swap-fit.md) differed in ordinary tracking features. Only 87 of 193 scored recipients met all three closeness limits. The closer half was selected by total matching cost before follow-up, and 72 of the 106 scored there met all three limits.

Substitution can create an implausible combination of movement, appearance and signaling. Retrospective tracking and incomplete follow-up can also influence the result. This experiment cannot establish that SMAD4 caused a fate decision or that every earlier reading needs to be collected.

## Reproduce

After [setup](../README.md#run-the-experiments), the scorer rebuilds the [forecast and assignment files](night-swap-fit.md#reproduce), checks those files before opening test endpoints and verifies all repeated field scores against the earlier visit study.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m space_temp.night_swap_score --data data/teague
diff -r results/night/swap runs/night/swap
python -m unittest discover -s tests -p "test_night_swap*.py"
```

[Code](../src/space_temp/night_swap_score.py) · [Tests](../tests/test_night_swap_score.py) · [Wells and markers](../results/night/swap/summary.csv) · [Fields](../results/night/swap/fields.csv) · [Scored match quality](../results/night/swap/scored_balance.csv) · [All random draws](../results/night/swap/random.csv)
