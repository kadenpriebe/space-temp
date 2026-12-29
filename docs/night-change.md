# A bright nucleus is easier to forecast than a change in its rank

**The early average ranked future brightness with correlation 0.662. The model using the ordered history ranked future brightness changes at 0.180. Its score for which nuclei would move up the ranking was −0.016.** Knowing which nuclei stay bright and knowing which ones will overtake their peers are different problems.

We [planned this comparison](night-change-plan.md) on recordings already used for [predicting levels](night-spacing-score.md). We then [froze forecasts](https://github.com/kadenpriebe/space-temp/commit/11d1008e55e88d2f4af40d2f34272aee3efb3995) for 7,308 nuclei before computing the new differences. The 30 reporter genes did not enter training. Each recording tracks one reporter, and these test recordings are familiar.

## Two windows in the future

Imagine two nuclei. The first rises from 100 to 120. The second rises from 20 to 30. The first is brighter and gains more units. Neither passes the other. If the whole image becomes brighter by the same factor, bright cells can gain more units without changing their place in the ranking.

For each nucleus, average frames +1 to +3, then average frames +6 to +8. We ask two questions. Which nuclei gain more brightness units between those windows? And which gain more places in their movie’s ranking? Neither difference includes the current measurement. The second question is a stress test using the forecasts trained for the first task.

| Predictor | Change in brightness | Change in rank |
| --- | ---: | ---: |
| Current frame | 0.161 | −0.026 |
| Mean and spread plus current | 0.182 | −0.019 |
| Earlier values sorted by size | 0.189 | −0.005 |
| Earlier frames scrambled | 0.171 | −0.027 |
| **Earlier frames in order** | **0.180** | **−0.016** |
| Reverse past order at prediction | 0.151 | −0.018 |
| Omit explicit neighborhood features | 0.183 | −0.013 |
| Omit reporter signal and neighbor features | 0.095 | 0.015 |
| Recent minus earliest brightness | 0.165 | 0.009 |
| Earlier mean brightness alone | 0.147 | −0.068 |

Each entry is Spearman correlation across nuclei within a recording, averaged over recordings within a gene and then over genes equally. The ordered model beat the current image on 20 of 30 genes and exceeded 0.10. The gain was only **0.0195**, below the required 0.030. It ranged from 0.0134 to 0.0263 after omitting each gene in turn. Sorted and summary features both scored higher, so the evidence for a benefit from chronology fell short too.

A total of **3,530 of 7,308** nuclei could be scored in 44 of 45 movies. Every gene remained represented. We require continuous names through frame +8. Divisions and track loss can change who is represented in either comparison. A change score also depends on the noise of two future measurements.

## Does a forecast work in another embryo?

We matched the same named nuclei across different recordings of the same reporter. The model used the history in one movie to predict changes in a second movie. The second movie supplies the outcome. The first need not have a complete future. These are **different cells** matched by lineage names across embryos.

| Recording pairs | Genes | Current | Ordered | Sorted | Ordered gain over current |
| --- | ---: | ---: | ---: | ---: | ---: |
| All 32 directed pairs | 13 | 0.146 | 0.156 | 0.155 | +0.0101 |
| 22 with disjoint recorded dates | 9 | 0.180 | 0.181 | 0.190 | +0.0011 |

These are changes in brightness. On the date-disjoint subset, the ordered model's score for change in rank was 0.012. The mean signal in one movie ranked late levels in the other at 0.410. The subset is small, pairs reuse recordings, and different movies can have different frame durations. Shared lineage patterns, preparation, reporter behavior or optical effects could contribute to the agreement. The experiments give little reason to treat a good forecast of levels as evidence for predicting a change in cell state.

## Reproduce

The [scoring code](../src/space_temp/night_change_score.py) first reruns the [training and forecast step](night-change-fit.md) and verifies the complete fingerprints. During review we fixed a precision issue in the secondary check. Subtracting percentile ranks could split exact ties. We now subtract integer or half-integer ranks directly. This left all forecasts, primary scores and both pass decisions unchanged.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m space_temp.night_change_score --data data/EPIC-2011.zip
diff -r results/night/change-score runs/night/change-score
python -m unittest discover -s tests -p 'test_night_change*.py'
```

[Tests](../tests/test_night_change_score.py) · [Decision](../results/night/change-score/decision.csv) · [Scores](../results/night/change-score/summary.csv) · [Genes](../results/night/change-score/genes.csv) · [Movies](../results/night/change-score/movies.csv) · [Coverage](../results/night/change-score/coverage.csv) · [Pairs](../results/night/change-score/pairs.csv) · [Across recordings](../results/night/change-score/replication.csv)
