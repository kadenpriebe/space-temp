# Space-Temp

**How much can we predict about a living tissue from a few measurements? What should we measure next?**

Imagine two cells in an **organoid**, a tiny 3D tissue grown in a lab. At hour 4, they give off about the same amount of fluorescent light. Four hours earlier, one was much brighter than the other. **Will they still look alike four hours later?**

![Illustration of two cells in one organoid. Their signals rise and fall to the same value at hour four. Their values at hour eight are unknown.](docs/figures/two-histories.svg)

Space-Temp tests whether a cell’s neighbors, its past and the molecules it contains can help us predict what it will do next. The practical goal is to help a scientist decide whether to **measure another molecule, look somewhere else or come back later**.

The goal is to extend [CONCERT](#the-model-i-want-to-build), a model of how cells respond to changes in their surroundings, into a **multimodal, spatiotemporal model**. That means combining different kinds of measurements across space and time. The public datasets each cover part of that problem. Our tests keep the samples separate. No single model here has observed a living organoid’s RNA, proteins and images together over time.

[Read the main findings](docs/night.md) · [Check the 22 methods](docs/night-scorecard.md) · [Run the experiments](#run-the-experiments) · [Browse studies](docs/night-index.md) · [See the datasets](#space-temp-atlas)

## What did we learn from the two cells?

We [tested the drawing](docs/night-matched.md). We paired cells with similar brightness at hour 4 but different starting points. Averaging two readings picked the brighter cell at hour 8 about **73%** of the time, versus **48%** using only the latest reading. Then two problems appeared.

- We could score just **24 of 149 pairs** in the first three movies. Often one or both cells disappeared from the tracking record.
- In a set of ten additional movies, nine had scorable pairs. The advantage shrank to **one percentage point** when we weighted recording groups equally. Giving every pair the same weight reversed the result.

The next question is what a second image actually buys. It might reveal a change, or just give a less noisy estimate of how bright the cell already was.

## Would a better forecast change what we do?

Suppose a microscope can keep following only **three cell families in each field**. We used human stem-cell movies to replay that decision. At hour 24 the model had to choose families likely to show a strong signal for a protein called ISL1 later.

![Five images spaced across a day found eight high-ISL1 families versus four with a late burst or just the latest reporter image. Requiring every member to have an outcome left four versus three.](docs/figures/night-slots.svg)

The advantage [shrank when we required a result for every family member](docs/night-members.md). When we reversed the training and test dates, the same spaced schedule found **2 of 12**, versus **3 of 12** for the burst. We had already used the earlier date to choose those times.

We also checked 495 schedules against the current image and a burst of five images. In a follow-up analysis, 110 schedules [ranked families better for this exact outcome](docs/night-agreement.md) on both dates. Only 11 of those also passed the three-slot selection rule. The two dates are familiar and the limit of three slots is hypothetical.

[Reproduce this study with one command](docs/night-replay.md) · [See the original targets and what missed](docs/night-scorecard.md)

## Five questions guide the project

| Question | What we learned so far |
| --- | --- |
| Can one kind of measurement predict another? | In human stem cells, [earlier signaling](docs/night-visit.md) helped rank later protein stains. In a separate experiment, a [live signal predicted RNA](docs/night-transcript-score.md) only weakly. |
| Can a model work in a new lab? | [Testing a different assay](docs/night-paired.md) exposed large errors. Adding [15 local measurements](docs/night-blend.md) helped on two tonsil sections. |
| Do nearby cells help? | Neighbors helped locate [broad tissue regions](docs/night-align.md). Much of the fine variation remained hard to predict. |
| Does a sample’s past help predict its future? | [Five readings](docs/night-atlas-score.md) improved forecasts for 27 of 30 embryo reporters. Predicting [which cells would change rank](docs/night-change.md) was much harder. |
| Can a model choose the next measurement? | [Planning around the region of interest](docs/night-boundary.md) helped. Waiting for each measurement before planning the next added little. |

## Why start with human tonsils?

Two labs studied **eight overlapping protein markers** in different tonsil samples. For the Tay lab data, we estimate each signal from [pairs of molecular probes](docs/night-margins.md). The Tay lab also measured RNA, which gives clues about which genes are active. The Coskun lab used mass spectrometry to measure ions, charged particles that give clues about the chemicals in the tissue.

![The Tay lab measured RNA and protein signals at 9,087 tissue spots. The Coskun lab measured proteins and 189 ion signals in 31,156 cells. Eight protein markers overlap across separate samples.](docs/figures/tonsil-studies.svg)

We tested the two arrows separately. Each study had two donors. We trained on one and tested on the other, then switched. For each prediction, we compared using a spot alone with including its four nearest neighbors.

| Prediction task | Using only that location | Adding neighbors |
| --- | ---: | ---: |
| 22 RNA signals → 8 estimates of protein abundance | 0.621 | **0.666** |
| 8 protein markers → 189 ion signals | 0.309 | **0.319** |

**Reading the scores.** Sort the locations from weakest to strongest signal. Spearman correlation tells us how closely the predicted order matches the measured order. A score of 1 means perfect agreement and 0 means the rankings show no overall agreement. The table gives the median score across targets.

**What changed in the [model search](docs/search-links.md)?** Averaging five models raised the RNA-to-protein score to **0.706**. [Combining the graph and other predictions](docs/night-consensus.md) reached **0.712** on those same two donors, short of the 0.721 target. The 22 inputs use total RNA across the full transcriptome for normalization. With a [larger RNA panel](docs/night-rna.md), a separate model reached 0.740. That model needed 128 genes instead of 22. The protein-to-ion score reached 0.329, but using only image coordinates scored **0.508**. We need to understand that spatial pattern before drawing conclusions about the chemistry.

**Could we predict a chemical map from RNA alone?** We would need RNA and chemical measurements at matching locations in the same specimen to check that prediction. A single molecule can produce several ion signals, so 189 signals need not mean 189 different metabolites.

[How the two tests work](docs/benchmarks.md#cross-modal-prediction) · [Scores for each target](results/multimodal/link_targets.csv)

## Can the model work in a new lab?

A protein called **CD20** helps locate immune cells called B cells. If we hide its entire map, can the model find where CD20 is strongest using six other protein maps?

![Schematic example. Six visible protein maps go into a model. Its estimated CD20 map is compared with the hidden measurement. Darker dots indicate stronger signals.](docs/figures/hidden-protein.svg)

*Illustration only. Darker dots indicate stronger signals.*

We trained on the Tay and Coskun studies and tested on **8,856 locations** in two [SpatialGlue tonsil sections](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE263617). Seven of the eight markers appear in all three studies. We left out CD38 and took turns hiding each of the other seven.

We trained one piece of CONCERT from scratch, its [neighborhood module](src/space_temp/concert_niche.py). To check whether location matters, we gave it real neighbors, randomly reassigned neighbors or no neighbors. We also tried **ridge regression**, a simpler model that learns a weighted sum of the inputs.

| Training data and model | As supplied | After rescaling |
| --- | ---: | ---: |
| Coskun only, with neighbors | 0.470 | **0.177** |
| Tay only, with neighbors | 0.476 | 0.153 |
| Both labs, shuffled neighbors | 0.481 | 0.163 |
| Both labs, no neighbors | 0.482 | 0.172 |
| Both labs, CONCERT neighborhood module | 0.492 | 0.175 |
| Both labs, spatial ridge regression | **0.505** | 0.174 |

These are our exploratory scores, averaged over seven markers and two sections. On the supplied data, combining labs helped and neighbors gave a small gain. The simple model scored highest.

**Why did 0.492 fall to 0.175?** We hid each marker after the external lab processed the data. If every reading is divided by a shared total, a hidden protein can still affect the six visible values.

We rescaled just the six visible inputs to check. That also changed how the test data compared with the training data. We can’t tell from the drop how much information, if any, leaked. In a [follow-up](docs/search-transfer.md), applying the same six-marker scaling in training and testing raised the new model’s score from 0.166 to 0.354 after tuning. The original 0.505 still leads on the supplied inputs. We still need new tissue with the target hidden **before** scaling raw antibody counts.

[Methods and marker names](docs/benchmarks.md) · [Original scores](results/transfer/) · [Rescaled scores](results/visible-only/)

## Does the past help predict the future?

We can test the opening question with real cell histories. In [three movies of mouse intestinal organoids](https://zenodo.org/records/21320892), we tracked a fluorescent signal called the Axin2 reporter. We used readings through hour 4 to predict brightness at hour 8.

We tested on one whole movie at a time. The error is relative to each movie’s median brightness at hour 4. **Lower is better.**

| How we predict hour 8 | Mean absolute error |
| --- | ---: |
| Keep the hour 4 reading unchanged | 0.193 |
| Average the readings at hours 0, 2 and 4 | **0.158** |
| Learn how to weight those three readings | 0.158 |
| Learn from those readings and nearby cells | 0.162 |

The simple average beat the latest reading in all three movies and matched the fitted model to three decimal places. The [model search](docs/search-time.md) reduced error to **0.149**. In a separate [timing test](docs/search-cadence.md), two well-spaced readings with geometry performed about as well as 21. We already knew the tracks from the full movies, and only 56 of 170 positions had usable tracks through hour 8. In the follow-up tests, 112 of those 170 positions met the input requirements at hour 4 and 56 had a scorable outcome.

A [geometry correction](docs/night-curvature.md) reached 0.143, then lost to simple averaging on additional movies. In a [second forecast](docs/night-return.md) about eight hours later, a correction learned from each movie’s past helped relative to earlier errors from other dates. The latest reading alone still beat the planned model.

[Forecast design and limitations](docs/temporal.md) · [Scores by movie](results/temporal/temporal.csv) · [Ten additional movies](docs/night-holdout.md) · [How weighting changes the answer](docs/night-weighting.md)

### How often should we come back?

Worm embryos gave us a larger test. In each movie a fluorescent signal reports on one gene. We trained on 85 genes, set aside 30 more, and compared what the same type of model could do with different numbers of images from each movie. The model also had tracking information.

![One, five or seventeen readings in the same embryo. Five readings gave similar average errors to seventeen when predicting four and eight frames ahead.](docs/figures/night-schedule.svg)

In this [earlier-stage comparison](docs/night-anchor-score.md), five readings captured **99%** of the improvement from seventeen at four frames ahead, and **92%** at eight. The gain varied too much across genes to conclude that five can reliably replace seventeen. Five evenly spaced readings worked slightly better than the five shown.

**Can we predict a different molecule later?** In [human stem-cell movies](docs/night-visit.md), the cells we could follow from hour 24 to a later protein stain gave an encouraging result. Adding four earlier reporter images to ordinary tracking and a current image raised the average correlation from 0.290 to 0.385. Restricting the analysis to uninterrupted tracks changed the comparison. In that smaller set the dense history scored 0.332 and five readings scored 0.222. The experiment involved just two test wells. Using the [four earlier readings directly](docs/night-burst.md) instead of interpolating them reached 0.402 in the original comparison and 0.279 with uninterrupted tracks.

<details>
<summary><strong>When did extra history fail to help?</strong> A separate six-chip RNA pilot</summary>

In a separate pilot using [Blainey and colleagues’ vascular chips](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE330414), I predicted the relative amounts of RNA released on day 7 by a small lab-grown model of blood vessels. Each reading pools RNA from many cells.

| Input | Average error across six chips |
| --- | ---: |
| Day 4 alone, fitted regression | 0.437 |
| Days 1 through 4, fitted regression | 0.439 |
| Day 7 average from two other chips under the same condition | 0.233 |

The other chips’ average won on all six tests. This required completed experiments under the same condition. The first two rows isolate the value of additional history. Adding days 1 to 3 gave no average improvement.

Each test held out one chip and used 200 genes selected on the training chips. Errors use log-transformed RNA abundance and cannot be compared to the movie scores. The [follow-up and code](docs/search-chip.md) show a small average gain from combining other chips with day 4. Earlier readings still gave no gain.

</details>

## The model I want to build

[CONCERT](https://zitniklab.hms.harvard.edu/projects/CONCERT/) predicts how a cell’s surroundings shape its response to a change, such as switching off a gene. It also models 3D tissue and reconstructs missing times. In its study of colon inflammation, researchers sampled each mouse once. Space-Temp asks what **repeated observations of the same living sample** add to a forecast.

In the proposed model, each **encoder** translates one kind of measurement into a common format. The model combines those inputs with nearby cells and earlier readings.

![Proposed architecture. RNA, proteins, chemical signals and images feed a shared model alongside neighbors and earlier readings. The three goals are filling gaps, predicting a future state and guiding sampling.](docs/figures/proposed-model.svg)

| Capability | What CONCERT provides | Space-Temp direction |
| --- | --- | --- |
| Spatial context | A summary of neighboring cells | **Tested** with protein maps and a [recurrent organoid forecast](docs/night-sequence.md) |
| Response to an intervention | Predicts how gene activity changes | Reproduce the full baseline before adding new inputs |
| Time | Reconstructs missing time points | Compare with forecasts from the same sample’s past |
| Multiple measurement types | Spatial gene expression as the main prediction target | Combine RNA, proteins, chemical signals and imaging |
| Individual history | Its colitis example uses different mice at different times | Follow the same cells or tissue repeatedly |
| Measurement choice | Reconstructs unmeasured regions | Choose which region, time or molecule to measure next |

<details>
<summary>Where the proposed changes fit in the CONCERT code</summary>

The first row is the piece of CONCERT used here. The other rows describe possible changes to upstream code. The standalone forecasting and sampling experiments test those ideas separately.

| Starting point | Current use or proposed change |
| --- | --- |
| [NicheDescriptor](src/space_temp/concert_niche.py) | Summarize the four closest locations for the protein test. |
| [concert_benchmark](https://github.com/mims-harvard/CONCERT/tree/52d6ab560361fed2016ad8257a44a6b4a14e427b/models/concert_benchmark) | Add separate input encoders and predictors for each measurement type. |
| [concert_temporal](https://github.com/mims-harvard/CONCERT/tree/52d6ab560361fed2016ad8257a44a6b4a14e427b/models/concert_temporal) | Supply actual earlier readings and withhold every future observation. |
| [deconv_impute.py](https://github.com/mims-harvard/CONCERT/blob/52d6ab560361fed2016ad8257a44a6b4a14e427b/models/concert_benchmark/deconv_impute.py) | Extend missing-region tests to hide entire types of measurements. |
| [Evaluation code](https://github.com/mims-harvard/CONCERT/tree/52d6ab560361fed2016ad8257a44a6b4a14e427b/benchmark_evaluation) | Compare across labs, donors and measurement technologies. |

</details>

## What should the instrument measure next?

Suppose we can afford **10 more measurements**. Should we spread them evenly, sample randomly or let the model pick the spots where it expects to learn the most?

![Illustration of the sampling test. All three maps have the same starting spots and hidden scoring locations. Only the ten new readings change.](docs/figures/sampling-test.svg)

We [replayed this experiment](docs/search-sampling.md) on existing maps. Each strategy started with a complete RNA map and five random protein readings per section. We kept the same scoring locations hidden from every strategy.

Without a reference donor, a planned batch scored **0.674** against **0.631** for random sampling. A [model trained on another donor](docs/search-calibration.md) scored **0.720** before seeing any new protein readings. Adding 15 planned sites brought that to **0.726**. Waiting for each result offered no clear gain over choosing the whole batch at once. These are average rank correlations across protein signals on two donors.

A [follow-up on 256 new masks](docs/night-boundary.md) asked which region the user wanted to predict. At 15 sites, aiming the plan at that region scored **0.72508**, versus **0.71588** for general coverage. Updating a ranking-based plan after every reading scored just 0.00015 above its fixed version. These masks reuse the same two donors.

When we [tested a different assay](docs/night-budget.md), 15 targeted sites still improved on 15 general sites. They fell behind 30 general sites on both external tissues. Even [without an RNA map](docs/night-position.md), aiming at the region helped. At the same sites, adding RNA together with a reference model and a different predictor helped more than changing which sites we chose.

One last [test on the other lab’s tissue maps](docs/night-port.md) compared picking ten sites in a batch after the first five readings with picking them one at a time. Waiting for each new result changed average correlation by less than 0.001 on both tissues.

[First model search and controls](docs/search.md) · [All study notes](docs/night-index.md)

## Space-Temp Atlas

This guide highlights studies from researchers on six of the [15 teams funded by Biohub](https://biohub.org/blog/biologys-blind-spot/). These datasets come from separate studies. Full releases from the newly funded platforms remain unverified.

| Researchers and data | What was measured | Role in Space-Temp |
| --- | --- | --- |
| Savaş Tay · [Sprox-seq](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE304749) | RNA and protein proximity at 9,087 tonsil spots | **Tested** · Estimate protein signals from RNA |
| Ahmet Coskun · [scSpaMet](https://github.com/coskunlab/scSpaMet) | Proteins and ion signals in 31,156 tonsil cells, grouped into regions | **Tested** · Estimate chemical signals from proteins |
| Paul Blainey · [GSE330414](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE330414) | Daily RNA from vascular chips | **Separate pilot** · Predict day 7 |
| Savaş Tay · [NF-κB recordings](https://zenodo.org/records/6858118) | A molecular signal moving through a layer of cells | **Planned** · Forecast where the signal will spread |
| Ciro Chiappini · [Nanoneedle lipidomics](https://kcl.figshare.com/articles/dataset/Nanoneedle_Lipidomics_spatiotemporal/28557576) | Lipids in the same brain slices on days 0 and 5 | **Candidate** · Predict the day 5 map from baseline and treatment |
| Fei Chen, on Alex Shalek’s team · [Slide-tags](https://singlecell.broadinstitute.org/single_cell/study/SCP2169/slide-tags-snrna-seq-on-human-tonsil) | RNA from individually located tonsil cell nuclei | **Candidate** · Check whether predicted patterns follow tissue anatomy |
| Molly Stevens · [3D Raman imaging](https://zenodo.org/records/18661874) | Chemical maps of fixed neural organoids at different ages | **Candidate** · Estimate deeper signals from surface measurements |

The [SpatialGlue tonsil sections](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE263617) and [Kok et al. organoid movies](https://zenodo.org/records/21320892) come from two additional studies. We keep each study’s samples and coordinates separate. The longitudinal comparisons also use [EPIC worm embryos](docs/night-epic.md), [human stem-cell movies with registered protein stains](docs/night-teague.md) and [single cells with matched live signaling and RNA](docs/night-transcript.md).

## Run the experiments

Use Python 3.12. A CPU is enough. The tests use small examples and published summary tables. They require no raw research data.

To [check the three original targets](docs/night-scorecard.md) before installing dependencies, run `python src/space_temp/night_scorecard.py` from the repository root. To [retrain a single method or the full set](docs/night-benchmarks.md), install the dependencies and fetch the inputs for that task.

```sh
git clone --branch experiments/metric-search https://github.com/kadenpriebe/space-temp.git
cd space-temp
python -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints.txt -e .
python -m unittest discover -s tests -v
```

**Start with the organoid forecast.** The downloader retrieves about 0.8 MB of tracking data. Compare the output with the [reference scores](results/temporal/temporal.csv).

```sh
python -m space_temp.temporal.get_tracks --out data/tracks
python -m space_temp.temporal.forecast --data data/tracks --out runs/temporal.csv
```

**Run the tonsil experiments.** The first command downloads about 220 MB of public data and verifies file checksums. The next three run the transfer benchmark, the rescaling check and the two cross-modal predictions.

```sh
space-temp-fetch --data data
space-temp-transfer --data data --out runs/transfer
space-temp-transfer --data data --visible-only --out runs/visible-only
space-temp-links --data data --out runs/multimodal
```

Your outputs go in `runs/`. The repository includes [source code](src/space_temp/), [tests](tests/), [methods](docs/) and [aggregate results](results/). Source data stay with their original providers.

## Credit

Space-Temp is an independent research project built on [CONCERT](https://github.com/mims-harvard/CONCERT). The [neighborhood module](src/space_temp/concert_niche.py) comes from [CONCERT by Lin and colleagues, commit 52d6ab5](https://github.com/mims-harvard/CONCERT/blob/52d6ab560361fed2016ad8257a44a6b4a14e427b/models/concert_benchmark/concert_spac.py#L409-L452) and retains its [MIT license notice](src/space_temp/LICENSE-CONCERT.txt). The original Space-Temp code has no project-wide license yet.
