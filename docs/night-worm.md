# Is seeing a cell twice useful in a developing embryo?

We can test the organoid question in another lab and species. [Gan and colleagues](https://doi.org/10.17912/micropub.biology.001933) tracked named nuclei in nine live *C. elegans* embryos. They recorded 3D position and a fluorescent reporter for *pha-4*. Can two readings of one cell predict its brightness about six minutes later better than a single image of the embryo?

**We fixed 1,513 forecasts before checking the later readings.** The nine recordings span five acquisition dates. This tests the measurement idea across systems. The reporter, organism and time horizon differ from the [organoid study](night-freeze.md).

## What each forecast can see

A camera frame near minute 150 is the cutoff. Use the same named cell four frames before, at the cutoff and four frames later. Each gap is about six minutes.

| Forecast | Information used |
| --- | --- |
| Carry forward | Repeat the current signal. |
| Two readings | Average that cell’s previous and current signals. |
| Shrink toward the center | Average the current signal and the median over the entire current frame. |
| Nearby cells | Average the current signal and the mean of its four nearest other nuclei at the cutoff. |
| Shuffled history | Pair each current reading with an earlier reading drawn uniformly from the same embryo’s forecastable cells. |

**Primary rule.** The two-reading forecast must have at least 5% lower mean absolute error than both carrying forward and shrinking toward the center. It must beat both on at least four of five dates. We compare errors after dividing by the interquartile range of all finite signals at the cutoff, using linear interpolation. We also report errors in the original units. All nine cutoff scales are positive. Each embryo averages over scored cells. Average the embryos within each date and give every date equal weight. Keep the nine embryo results visible. A date is a grouping rule, without any guarantee of biological independence.

The other two rules are diagnostics. For neighbors we multiply the z coordinate by the supplied `zpixres` value of 5.7471 as an assumed axial scale, then use 3D Euclidean distance. Distance ties are broken by cell name. All valid nuclei at the cutoff can supply context, including those never scored. For shuffled history, average absolute error over every possible earlier reading in the embryo, including the correct match and cells subsequently lost. This gives the expected error under uniform permutation without drawing a random subset.

## Which cells count?

- Use the full recording identifier and exact lineage name as the key. Reject duplicate names within a frame. Among 1,851 named nuclei at the cutoff, 1,513 had continuous identities over the preceding four frame intervals, finite endpoint signals and finite current positions. We used all 1,513 for predictions. The names match observations and break distance ties. They are never numerical predictors.
- Only after fixing predictions, check for a continuous identity through the target and a finite target signal. No parent is replaced with a daughter. Report every lost track. A cell division may leave no unique future signal for the parent. The authors curated tracks retrospectively.
- Check how much losses could matter under the hypothetical assumption that a missing signal exists. Define gain as the comparator’s absolute error minus the two-reading error. By the triangle inequality the gain for a missing target lies between plus and minus the absolute difference in forecasts. Substitute both bounds, divide by the cutoff scale and average over all predicted cells using the same date weights.
- The cutoff is the frame closest to 9,000 seconds since imaging began, with ties going to the earlier frame. Across embryos, cutoffs were 8,988 to 9,042 seconds, history intervals were 361 to 372 seconds and forecast intervals were 361 to 374 seconds. The same elapsed time need not mean the same stage of development.

The target is the signed `blot` value in the CD table. Keep negative readings. Omit depth correction fitted on entire movies and alignment based on later developmental events. Optical effects, stable cell identity and correlated noise may affect prediction. A win here would support a second reading on these recordings. It cannot establish a molecular mechanism.

## Source and credit

The data come from [Figure 1F of Gan et al., LIVEtools](https://www.micropublication.org/journals/biology/micropub-biology-001933/). Their [figure code](https://github.com/johnmurraylab/LIVEtools-paper/blob/adb6f8cb8b8492e7312f3050cea24fbe1c43796c/microPubFig.R#L100-L130) uses the [JIM767 recordings](https://github.com/johnmurraylab/LIVEtools-paper/tree/adb6f8cb8b8492e7312f3050cea24fbe1c43796c/JIM767_25). The [tutorial](https://github.com/johnmurraylab/LIVE_tools/blob/69ddf6c4451d8adce4bd78efc460fe87ed9234f5/GettingStarted.Rmd) identifies the reporter column and notes a mutant background for JIM767. The [time reader](https://github.com/johnmurraylab/LIVE_tools/blob/69ddf6c4451d8adce4bd78efc460fe87ed9234f5/R/LineageProcessing.R#L34-L48) identifies the frame and elapsed time in the second and third fields of the TIME tables. We join these explicitly.

The paper repository does not specify a separate dataset license. Its files match the [example files](https://github.com/johnmurraylab/LIVE_tools/tree/69ddf6c4451d8adce4bd78efc460fe87ed9234f5/sample_data/JIM767_25) in the authors’ [MIT-licensed software repository](https://github.com/johnmurraylab/LIVE_tools/blob/69ddf6c4451d8adce4bd78efc460fe87ed9234f5/LICENSE.md). This project links to the authors’ files and publishes counts and fingerprints. It does not redistribute the raw recordings.

## Reproduce

After [installation](../README.md#run-the-experiments), run the following command from the repository root.

```sh
python -m space_temp.night_worm --data data/worm --out runs/night/worm
```

The [script](../src/space_temp/night_worm.py) downloads 27 checksum-pinned files totaling 14.24 MB. It verifies the full files and uses only observations in the history window for prediction. The [cutoff table](../results/night/worm/prefix.csv) lists the timing and cell counts. Each [fingerprint](../results/night/worm/predictions.csv) covers the sorted cell IDs, embryo IDs, timing, scale, earlier readings and predictions rounded to six decimal places. Calculations retain full precision. The [tests](../tests/test_night_worm.py) use artificial trajectories.
