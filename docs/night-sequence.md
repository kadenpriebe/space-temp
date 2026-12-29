# Can a cell's changing neighborhood improve a four-hour forecast?

**A spatial recurrent model missed both targets.** On three original organoid movies, averaging two readings gave an error of 0.15292. The recurrent model raised it to 0.20766. On the additional ablation movies, a version that ignored neighbors had the lowest error. This experiment provides little reason to measure neighboring cells at every frame for this particular reporter.

## What the model saw

For each tracked cell we ask how bright its Axin2 reporter will be at hour 8. The model starts with the average at hours 0 and 4. It learns how much to adjust that average using information through hour 4. Each of 21 frames includes the cell's brightness, size of the sampled volume, depth and the same measurements averaged over up to five nearby cells in three dimensions.

We adapted [CONCERT's neighborhood encoder](../src/space_temp/concert_niche.py) for this task. We train the projection and pooling layers together with a gated recurrent unit, a neural network that updates a short memory at each frame. We cache the weighted neighbor average before its affine projection. Inputs to the encoder are clipped after averaging. This is a new time-series experiment using a component of CONCERT. We did not train the full published perturbation model.

## Same cells, different information

The columns show mean absolute error relative to the movie's current median brightness. Lower is better. The [plan](night-sequence-plan.md) fixed the full spatial sequence as the primary model. It needed at most 0.14148 by movie and 0.15135 by date on the original cohort.

| Inputs | Original, hold out movie | Original, hold out date | Expanded, original | Expanded, ablation | Expanded, WKS220 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current brightness | 0.19283 | 0.19283 | 0.20177 | 0.19032 | **0.41621** |
| Average of two readings | **0.15292** | **0.15292** | **0.16128** | 0.18121 | 0.42501 |
| Spatial sequence | 0.20766 | 0.20627 | 0.18646 | 0.18035 | 0.43601 |
| Cell only | 0.19370 | 0.19480 | 0.18801 | **0.17202** | 0.43400 |
| Reassigned neighbors | 0.18284 | 0.17598 | 0.18289 | 0.18113 | 0.43045 |
| Two spatial frames | 0.21100 | 0.20176 | 0.20416 | 0.18216 | 0.43527 |
| Scrambled middle frames | 0.20565 | 0.20648 | 0.19095 | 0.19031 | 0.42928 |

The first two columns train only on the original series and give each test movie equal weight, matching the [original evaluation](night-time.md). The last three train across series while withholding one entire session at a time. Each session gets equal weight within a series. This changes the original baseline because two movies share a date. The WKS220 series contributes one session. We had already inspected these movies in other analyses, so all comparisons here are exploratory.

## How much evidence is there?

| Series | Movies | Sessions | Tracks at cutoff | Tracks with a score |
| --- | ---: | ---: | ---: | ---: |
| Original | 3 | 2 | 112 | 56 |
| Ablation | 10 | 7 | 153 | 126 |
| WKS220 | 7 | 1 | 91 | 76 |

The entire pool has 7,405 examples from 516 overlapping time windows. Only the first window of each held-out movie is scored. A training example must have measurements along its track from the window start to the cutoff and an unbranched link to a measured target. Each split excludes all windows from held-out movies. The shared tracking annotations came from dense movies, so a two-frame comparison assumes identities are available. Missing future outcomes and [unequal numbers of tracks](night-weighting.md) constrain the conclusion.

We train eight seeds for each of 75 combinations of model and split, with 420 updates per fit. We sample sessions, movies, windows and then cells with equal probability at each step. The loss is smooth absolute error. The table scores the average prediction over seeds. Seed variation in the [summary](../results/night/sequence/summary.csv) measures training instability, not biological uncertainty.

## Reproduce

Use the [original tracks](night-time.md) and [additional recordings](night-perturbations.md). Run from the repository root.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_sequence --training data/tracks --data data/perturbations --jobs 2 --out runs/night/sequence
```

[Data windows](../src/space_temp/movie_windows.py) · [Model](../src/space_temp/night_sequence.py) · [Tests](../tests/test_night_sequence.py) · [All window counts](../results/night/sequence/windows.csv) · [Individual fits and movie scores](../results/night/sequence/folds.csv)
