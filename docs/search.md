# Which measurements earned their place?

**A second reading helped forecast organoid brightness. Knowing where to take protein measurements helped most when we lacked a reference donor.** Neither result so far shows that a machine needs to adjust after every reading.

These experiments use separate public datasets. The tonsil maps come from fixed samples. The live organoid movies follow one fluorescent reporter. The vascular chips supply pooled RNA over time. No sample combines all of them. The scores below measure specific predictions, not the performance of a unified tissue model.

## If you can measure 15 sites

Suppose we already have an RNA map of the whole section. Our goal is to predict the relative strength of eight protein signals at locations that stay hidden. We start at five random sites and pick ten more. A planned batch covers a broad range of RNA profiles. A feedback strategy can wait for a measurement before choosing the next location.

![Planning improves average rank correlation by 0.04225 without a reference, and by 0.00103 with a reference donor and a quarter-strength correction.](figures/search-placement.svg)

| Question | What we found | Practical implication |
| --- | --- | --- |
| [Where should the sites go?](search-sampling.md) | Without a reference, random sampling scored 0.63136, a simple representative batch 0.66522 and planned coverage 0.67361. | Use the RNA map when choosing sites. Test a simple batch first. |
| [Do we need new measurements?](search-calibration.md) | Another donor alone scored 0.72002. Adding 15 planned sites per image increased that to 0.72621. | An existing reference changes the value of a new experiment. |
| [Does the pairing matter?](search-site.md) | Moving whole protein panels among those sites dropped the score to 0.70951. Shuffling the corrections gave 0.71861. | Correctly pairing the readings carries some information. The gain over buying nothing is 0.00619. |
| [Do we need feedback?](search-calibration.md) | With the reference, planning scored 0.72621 and two feedback rules scored 0.72625 and 0.72619. | No clear benefit from waiting for each result here. |

The table averages Spearman rank correlations across targets, then across repeated masks and images within each donor, giving both donors and both mask types equal weight. One mask hides scattered spots and one hides a region. The reference comparisons use a quarter-strength correction. The gain with a full correction reversed in the region test. The budget counts sites only. It leaves out the RNA map, the reference donor, assay setup and time.

## Model results and controls

**Rank correlation** measures how well a model orders sites by signal. Higher is better. **Mean absolute error** measures how far a forecast misses on average. Lower is better. Compare numbers within a row. Scores from different tasks use different units or averaging rules.

| Test | Starting point | Follow-up | What changed our interpretation |
| --- | ---: | ---: | --- |
| [RNA → eight protein estimates](search-links.md), median correlation | 0.66576 | **0.70607** | Five spatial models improved all eight targets. A [separate fixed model](search-cognate.md) still scored 0.645 after removing all nine corresponding RNA markers. Cell mixtures could explain some of this. |
| [Proteins → 189 ion signals](search-links.md), median correlation | 0.31948 | 0.32885 | Image coordinates alone scored **0.50831**. Position is a stronger predictor than the measured proteins here. |
| [Transfer to a third lab](search-transfer.md), original inputs, mean correlation | **0.505** | 0.501 | The original spatial ridge model still leads. [Protein-specific model pairs](search-ensemble.md) looked better in the source labs and fell to 0.495 in the third. |
| [Transfer with six visible markers rescaled](search-transfer.md), mean correlation | 0.166 | **0.354** | Matching scaling at training and test got to 0.315. Tuning the penalty on the two source labs brought it to 0.354. This is a separate sensitivity test. |
| [Organoid signal four hours ahead](search-time.md), error | 0.15742 | **0.14893** | The average of four models selected within training cut error by 5.4% versus the original geometry model. Averaging just hours 0 and 4 got to 0.15292. |
| [Vascular chip RNA on day 7](search-chip.md), error | 0.23274 | 0.23116 | The reference blend with a day 4 correction won on three of six chips. Adding days 1 through 3 changed no selections. |

### Could we take fewer pictures?

The [time-order test](search-order.md) found that identifying the start of the brightness history and adding a trend helped. Once the first and current readings were known, ordering the intermediate readings added no clear benefit. That test still used summaries of every frame.

The [sampling frequency test](search-cadence.md) then removed the intermediate readings altogether. With the same five summaries, two frames scored **0.15169**, three scored **0.15147** and 21 scored **0.15240**. The simulations retain the track identities from dense movies. In real sparse imaging, tracking itself might fail.

## What would convince us?

All results are exploratory. We inspected these data repeatedly while choosing model families and controls. Holding whole donors or movies out of individual fits helps, but the same samples informed the project. The two tonsil donors per study, two external sections, three movies and six chips limit the claims. Only 56 of 170 positions in the movies had the required complete tracks.

For the next test, freeze the model and compare a reference alone, 15 random sites, a simple representative batch, planned coverage and feedback on **new donors**. Use identical hidden regions and record all acquisition costs. Decide in advance how much improvement is worth the added cost. Evaluate paired differences across donors. If feedback cannot beat a preplanned batch by that amount, keep the simpler design.

The separate live-tissue question needs fresh movies. Choose eligible positions at the forecast cutoff, account for lost tracks and compare sparse and dense inputs on the same future target. A map of a fixed tissue cannot answer that question.

## Reproduce

Follow the [installation instructions](../README.md#run-the-experiments). Each linked experiment above has a command, its data source and the corresponding [result tables](../results/search/). Run the full unit test suite with `python -m unittest discover -s tests -v`. The unit tests use synthetic inputs. Checking the published scores requires the public data.
