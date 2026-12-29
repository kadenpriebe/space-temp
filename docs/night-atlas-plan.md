# Can a model forecast a reporter it has never seen?

We want to learn a rule for when an earlier measurement helps on a **new reporter**. We can test this using the [Waterston Lab’s developmental recordings](night-epic.md). Each movie follows named nuclei in a developing embryo. Different reporters come from separate recordings. We never pretend that two genes were measured simultaneously in the same cell.

This test is separate from the three original development goals and the *pha-4* transfer test. The rules below are set before fitting on the archive or examining follow-up brightness. Initial screening used archive names, recording metadata, cell names, frame numbers and cutoff counts.

## Which data can enter?

1. Reserve all filenames containing pha4, pha-4 or AF16 for exclusion. Use recordings with matching EPIC experiment records, an RW strain, a named assayed gene, no treatment, and a promoter or protein fusion. Keep the source catalogue and all exclusions. Merge gene names differing by case or a trailing single-letter isoform suffix. Use no gene labels as predictive features.
2. For each recording, stop at the first frame with at least 200 distinct named nuclei. Do not use a later frame as a fallback. Require a unique name per nucleus and frame, finite signal and positions across the cutoff and the four preceding frames, and positive signal interquartile range at the cutoff. Only use past and present values in features. Use all available nuclei in the corresponding frame for neighbors.
3. Predict the signed `blot` reporter signal four frames ahead. The archive does not establish identical frame durations, so report leads in frames. Score only continuously tracked names with a finite target. Keep a count and bounds for losses. Normalize errors by each movie's cutoff interquartile range. Give each scored cell within a movie equal weight, then average movies per gene and give each gene equal weight.
4. Hold out a quarter of the gene names by a deterministic assignment. Take the first eight hex digits of SHA-256 of the string `epic1|` followed by the normalized gene name, interpret them as an integer and use remainder zero modulo four for the test set. The other genes supply development data. Exclude development recordings sharing a strain, recorded acquisition date or eight-digit acquisition prefix with a test recording. Assign development genes to four validation folds by the same rule with `inner1|` and drop any exposures shared between that fold and its training set. Check aliases and duplicate records before scoring. This is a test within one public archive.
5. Fit and choose models entirely on development recordings. Make predictions for **every forecastable cell** in the reserved movies and commit fingerprints before resolving their later observations. Do not require visible future labels to assign a split or build a neighborhood.

## What has to win?

The primary comparison uses these inputs, with exactly the same cells in every arm.

| Arm | Available information |
| --- | --- |
| Snapshot | The current signal, its rank, broad lineage, position, size and current neighbors |
| Spatial history | The same observations for all five frames |
| Two snapshots | The first and the current observation |
| Cell history | The cell's own history, position and lineage with its neighbors withheld |
| Scrambled middle | The same five snapshots, keeping the endpoints and reordering the three middle observations |

Local geometry uses distance after scaling each coordinate axis within the frame. These are approximate neighbors in a normalized embryo, not verified cell contacts. Use paired ablations with the same optimization budget. Include carry-forward as a fallback, averaging two readings, and simple regularized predictors alongside neural candidates. Evaluate multiple seeds and group-weighted training. Select by average validation error over genes within the development set. Record the full search and the selected options. Use the fixed tie order of the implementation.

- **History claim.** The selected spatial history predictor needs at least 5% lower mean absolute error than both the selected snapshot and carry-forward. It must beat the selected snapshot on at least 60% of held-out genes. Report per-gene results so a small number of large gains cannot silently determine the claim.
- **Spatial claim.** Require a further 2% reduction relative to cell history and improvement on a majority of held-out genes. History can help even if space does not.
- **Frequency claim.** Require a 2% reduction relative to the two-snapshot model and improvement on a majority of genes. Separately compare scrambled middle frames to distinguish needing many observations from needing their order.

These thresholds are exploratory engineering criteria. Reporter abundance, reporter maturation, tracking quality and acquisition settings all influence the signal. Predicting future fluorescence is a narrower problem than predicting cell fate or gene regulation.
