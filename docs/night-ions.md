# Does the protein panel improve an ion map beyond position alone?

**The protein panel did not improve the location model in this test.** Adding the eight proteins reduced median correlation from 0.50077 to 0.49089. A single spatial pattern learned without any protein measurements scored 0.58739 in a separate exploratory check.

| What the model could use | Held out A | Held out E | Combined |
| --- | ---: | ---: | ---: |
| Original four position terms | 0.40891 | 0.58753 | 0.50831 |
| Position terms chosen on the training donor | 0.41382 | 0.57434 | **0.50077** |
| Same position model plus protein correction | 0.41368 | 0.57044 | **0.49089** |
| Same correction shuffled among nearby locations | 0.41322 | 0.56917 | 0.49014 |
| Position model with test coordinates rotated or reflected | 0.08994 | 0.12992 | 0.10965 |
| Position model with wrong channel assignments | 0.03049 | 0.01291 | 0.02150 |
| One shared position pattern, exploratory | 0.41135 | 0.74507 | 0.58739 |
| Two shared position patterns, exploratory | 0.40330 | 0.59037 | 0.50575 |

Higher rank correlation means better ordering of the regions. The combined column takes the median after averaging donor scores for each channel. It can differ from the average of the two displayed medians.

### What the controls tell us

- **A gain within a donor failed to transfer.** Both training donors selected a half-strength protein correction. Both held-out donor medians fell. Across the two donors, 44 of 189 channels improved and 145 worsened. The partial correlation for the protein correction after removing the selected position trends was −0.02617. This uses a different position basis and predictor from the [earlier diagnostic](search-links.md).
- **Image orientation mattered.** Rotating or reflecting the coordinate inputs at test time lowered the field median in every image when averaged over the seven transformations. Both anatomy and how the images were collected could produce this dependence.
- **Many output channels can share one pattern.** Imagine a map where signal rises toward one corner. Some channels may follow this map and others may run in the opposite direction. Swapping channel names can produce a low average correlation simply because the signs cancel. In the two training fits, 92 and 71 channels respectively had the opposite sign to the majority on the leading spatial pattern. Keeping only that pattern improved the overall score mainly because of donor E. This observation needs new samples.

A useful next check would test images collected with different tissue orientations and known instrument axes. These two donors cannot establish that a shared spatial trend identifies specific molecules or that protein measurements are generally uninformative.

## Decision rule fixed before the new comparisons

Reuse the [11 scSpaMet fields](benchmarks.md#cross-modal-prediction), with 839 regions, eight protein inputs and 189 mass channels. Keep one donor out and use whole fields from the other donor for every choice, then swap. Average Spearman correlation across fields within a donor, then donors within a channel. Take the median across channels. The original position model scored 0.50831 on these same samples. This is a follow-up on familiar donors.

**Primary test.** Compare a coordinate model to that same model plus a correction predicted from protein features. Require a gain of at least 0.010 in the final median and a positive gain in both donor medians to call this a meaningful improvement in this benchmark. This is an exploratory research threshold.

1. **Position first.** Leave out each training field in turn. Compare the original four terms, squared distance from center with a quadratic term, and all two-coordinate polynomials through degree two, three or four. Scale each feature within its field. Select the feature set and ridge penalty with the best median channel score after averaging the validation fields. Use penalties 0.0001, 0.001, 0.005, 0.02, 0.1 and 0.5.
2. **Additional protein information.** Remove the fitted coordinate basis and intercept from training outcome ranks and from each field's observed protein features. Fit ridge regressions on the residuals. Compare local ranks and ranks with [three spatial scales](search-links.md), each at the same six penalties, scaled by 0.25, 0.5 or 1 when added to the predicted position trend. Use the same training fields to choose one setting for all channels. Keep the original position forecast if none improves its validation score. Also retain the best nonzero correction as a diagnostic.
3. **Separate stress tests.** Reorient the held-out coordinates using the seven other rotations and reflections of a square. Keep the measured targets fixed. Separately, shuffle the fitted nonzero corrections among regions in the same two-by-two tile, moving each predicted panel together. Average scores across 64 shuffles with a fixed seed. Finally, for each channel, compare a correctly matched forecast with the average correlation of the other 188 predictions against that channel. This measures how much the identity of the output matters.
4. **Local diagnostic.** Report partial rank correlation of the best nonzero correction after removing the selected coordinate basis from both prediction ranks and outcome ranks. Compare the same score with the wrong channel assignments. This diagnostic uses held-out outcomes only when scoring. Neither the controls nor the diagnostics may replace the primary comparison.

Each training field has equal total weight. No model choice sees a held-out donor's ion values. Selection within one donor offers limited protection against shared technical effects. These controls cannot distinguish a measurement artifact from anatomy or establish a biochemical mechanism.

## Follow-up diagnostic fixed after the primary test

A low wrong-channel score could arise from one shared gradient if some channels follow it in reverse. To check this explanation, fit the selected position model on the training fields and apply it to those fields. Center the predictions by field and weight each field equally in a singular value decomposition. Keep only the first or first two spatial patterns by projecting the held-out position predictions onto the corresponding channel loading vectors learned in training. Retain the signed loadings. Score the held-out predictions with the same protocol. This exploratory diagnostic cannot change the primary outcome.

## Reproduce

Install the package using the [README](../README.md#run-the-experiments), then run the following from the repository root.

```sh
space-temp-fetch --data data
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_ions --data data --out runs/night/ions
```

[Source](../src/space_temp/night_ions.py) · [Tests](../tests/test_night_ions.py) · [Donor scores](../results/night/ions/summary.csv) · [Selections](../results/night/ions/choices.csv) · [Fields](../results/night/ions/fields.csv) · [Channels](../results/night/ions/channels.csv)
