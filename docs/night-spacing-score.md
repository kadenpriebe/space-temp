# Should five readings cover four frames or sixteen?

**The model benefited from repeated readings at both forecast horizons. Neither evenly spaced schedule won the planned comparison.** Giving the model five consecutive images reduced error relative to a trained snapshot by 5.75% at four frames and 5.68% at eight. Spreading those same five images over a longer history produced slightly lower average errors, with considerable variation by reporter.

These are forecasts of fluorescence in named nuclei from the [EPIC embryo archive](night-epic.md). The four-frame results revisit reporters we had [scored before](night-atlas-score.md). The eight-frame results test a new forecast horizon on the same reporters. Each recording follows an individual reporter. Different genes come from separate experiments.

## What does the same model do with different schedules?

Frame 0 is the current image. Earlier readings are listed by how many frames ago they occurred. Every row uses the same tracked cells at a given lead. Lower is better. We measure mean absolute error in units of the current image’s interquartile range, then average movies within each gene and give all 30 genes equal weight.

| Schedule | Frames ago | Four ahead | Eight ahead |
| --- | --- | ---: | ---: |
| Carry forward current brightness | 0 | 0.68153 | 0.86884 |
| Trained snapshot | 0 | 0.58934 | 0.72317 |
| Two adjacent | 0, 1 | 0.56630 | 0.70111 |
| Two over four frames | 0, 4 | 0.57706 | 0.70326 |
| Two over sixteen frames | 0, 16 | 0.56905 | 0.69388 |
| **Five close** | 0, 1, 2, 3, 4 | **0.55543** | **0.68206** |
| Five intermediate | 0, 2, 4, 6, 8 | 0.55816 | 0.67143 |
| **Five wide** | 0, 4, 8, 12, 16 | **0.55355** | **0.67155** |
| Five concentrated near the present | 0, 1, 2, 3, 16 | 0.54200 | 0.66462 |
| Five concentrated in the past | 0, 13, 14, 15, 16 | 0.55936 | 0.68013 |
| All seventeen | 0 through 16 | 0.53921 | 0.64977 |

The [primary test](night-spacing-plan.md) required 2% lower error and wins on at least 18 of 30 genes at each lead. Close won on **21 genes** at four frames yet had 0.34% higher mean error. A few larger losses outweighed the smaller gains. At eight frames it won on 15 genes and had 1.57% higher mean error. The reverse comparison also missed. This leaves open which schedule will perform better in a new recording.

Averaging the five signals directly gave a different answer. Close beat wide by **17.52%** at four frames and **15.55%** at eight. The errors were 0.62214 versus 0.75425 and 0.82482 versus 0.97664. A forecast that treats every reading equally can be sensitive to old information. The trained model also sees the current reading separately.

## Does the order matter?

The main model knows the current frame and summarizes the selected frames by their mean and spread. For the wide schedule we also gave a network separate inputs for each frame. A control used the same architecture with the four earlier frames permuted together for all nuclei within each movie. Each model trained and predicted with its own input convention.

| Wide schedule | Four ahead | Eight ahead |
| --- | ---: | ---: |
| Summary without earlier order | 0.55355 | 0.67155 |
| Chronological inputs | 0.55099 | 0.67338 |
| Earlier frames scrambled | 0.56099 | 0.67323 |

Ordering reduced four-frame error by 1.78% against scrambling and 0.46% against the summary. At eight frames the ordered model trailed both. The timing test required a 2% reduction and at least 18 wins against **each** control at both leads. It missed.

**A schedule worth testing independently.** Keeping endpoints 0 and 16 fixed and shifting the three middle readings toward the present reduced the summary model’s error by 3.10% and 2.28% relative to concentrating them in the past. The chronological model with readings at 0, 1, 2, 3 and 16 scored 0.53940 and 0.65155. Those averages were within 0.3% of the summary model with all seventeen images, though the five-reading model won on only 12 and 13 genes. We noticed this comparison after inspecting the results. It changes the architecture and budget together and cannot establish equivalence or prove that five frames suffice.

## How much did the choice of tracks matter?

Of 9,082 named nuclei at cutoff, 8,190 had five continuous readings and 7,308 had the required seventeen. The longer history removed 882 nuclei from the [earlier comparison](night-atlas-score.md). We retained 5,637 of 7,308 tracks at four frames (77.1%) and 3,530 at eight (48.3%). One recording of *nhr-25* lost all 182 tracks at both leads. The remaining 44 recordings still cover all 30 genes.

**The four-frame result changes direction when we restrict it to tracks that survived eight frames.** With those same 3,530 nuclei, close scored 0.51495 against 0.52615 for wide, a 2.13% reduction on average and wins on 23 genes. This is a diagnostic based on future survival. It cannot replace the primary comparison.

If every missing track had a meaningful future signal, the difference in its absolute errors could be no larger than the distance between its two predictions. Applying that bound to all missing outcomes gives a possible full-population gain for close over wide of −0.04635 to +0.04461 at four frames and −0.16136 to +0.15600 at eight. Either direction is possible. In practice, division can end the original cell’s identity.

The [comparisons](../results/night/spacing-score/comparison.csv) also report sensitivity to omitting one gene and to 10,000 resamples of 29 groups linked by acquisition dates. They describe variation among the observed genes. All training and evaluation movies came from one archive, and frame durations can differ.

## What does this say about Space-Temp?

Repeated readings remain useful even for the longer forecast. The close model beat the trained snapshot on 27 of 30 genes at four frames and 28 at eight. It also beat the two readings at the same endpoints by 3.75% and 3.01%. The forecast horizon mattered for training. Applying the four-frame close model unchanged at eight gave error 0.71318. Training for eight reduced that to 0.68206.

The findings support testing a few recent readings plus one earlier observation. They leave open whether the gain reflects noise reduction, reporter maturation or underlying biological change. This replay assumes a curated track and gives no estimate of instrument time or phototoxicity.

## How the forecasts were locked

The [sampling plan](night-spacing-plan.md) fixes the same 85 training and 30 test genes as the [original EPIC split](night-catalog.md). The four-frame test is exploratory because this project had already examined those outcomes. The eight-frame test adds a previously unscored lead on the same recordings. We [published both sets of predictions as fingerprints](https://github.com/kadenpriebe/space-temp/commit/070faf75b07d2307e71b49b08d3b81de8b1123fc) before resolving either test for this comparison.

We kept the first frame with 200 named nuclei as the forecast origin. We required each name to be present throughout the preceding 16 frames and at the origin, even for a model given a single reading. At a selected frame a reading includes fluorescence, rank, position, size, lineage group and summary statistics for nearby nuclei. Other frames between the earliest and latest readings supplied only the tracking check for that schedule.

For every schedule we refit the [same network](night-atlas-fit.md) on development genes at the relevant lead. It receives the current features plus the mean and standard deviation of features across the selected frames. It knows which observation is current, but cannot tell which of the earlier ones came first. We fixed the 64-unit architecture, three initializations, smooth absolute loss and 1,600 updates before training. Of 24,889 history-eligible training tracks, 19,902 were scorable at four frames and 12,791 at eight. All 85 genes remained represented at each lead.

The forecasts cover 32 methods for all 7,308 eligible test nuclei at each lead. The scorer retrained the models, verified the per-recording fingerprints for [four](../results/night/spacing/lead4.csv) and [eight](../results/night/spacing/lead8.csv) frames, then read follow-up fluorescence. A lost name ends the track. No daughter is substituted for a parent.

## Reproduce

After [setup](../README.md#run-the-experiments), obtain the [verified EPIC archive](night-epic.md). The scoring command rebuilds and checks both forecast sets. The separate forecast command lets you inspect the lock without evaluating test outcomes. Seven-decimal fingerprints can vary with software and hardware. We used the [same software versions as the original challenge](night-atlas-fit.md#reproduce).

```sh
python -m space_temp.night_epic --data data/EPIC-2011.zip
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m space_temp.night_spacing --data data/EPIC-2011.zip --out runs/night/spacing
diff -r results/night/spacing runs/night/spacing
python -m space_temp.night_spacing_score --data data/EPIC-2011.zip --out runs/night/spacing-score
```

[Forecasts](../src/space_temp/night_spacing.py) · [Forecast tests](../tests/test_night_spacing.py) · [History eligibility](../results/night/spacing/history.csv) · [Training follow-up](../results/night/spacing/development.csv) · [Scorer](../src/space_temp/night_spacing_score.py) · [Scoring tests](../tests/test_night_spacing_score.py)

[Decisions](../results/night/spacing-score/decision.csv) · [All methods](../results/night/spacing-score/summary.csv) · [Comparisons](../results/night/spacing-score/comparison.csv) · [Per gene](../results/night/spacing-score/genes.csv) · [Per movie](../results/night/spacing-score/movies.csv) · [Track losses](../results/night/spacing-score/retention.csv)
