# What if every nucleus had constant brightness?

**We simulated cells whose true brightness never changed. A model could still predict later changes in the recorded images.** If an imaging error builds up and fades over several frames, the order of earlier readings can tell the model when that error will subside.

We reused the [EPIC change forecast](night-change.md) and replaced every measurement with synthetic data. The model sees 17 frames ending at frame 0. It predicts which nuclei gain the most brightness between frames +1 to +3 and frames +6 to +8, averaging each window. Neither window includes an input frame.

## Can a static signal pass the tests?

Current uses the latest image. Ordered adds summaries of the preceding images in four consecutive intervals. Scores are Spearman correlations across nuclei, averaged over recordings within each reporter group, then equally over groups and over five synthetic draws. The range shows the smallest and largest Ordered scores. The rank column asks which nuclei move up the brightness ranking, using the same predictions. The last two columns count how often the original [change and timing criteria](night-change-plan.md) passed.

| Observation error | Current | Ordered | Ordered range | Rank change | Change pass | Timing pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Independent | 0.000 | -0.008 | -0.027 to 0.006 | -0.013 | 0/5 | 0/5 |
| Persistent | 0.183 | 0.321 | 0.307 to 0.343 | 0.313 | 5/5 | 0/5 |
| Smooth | 0.231 | 0.429 | 0.422 to 0.444 | 0.423 | 5/5 | 5/5 |
| Smooth with shared bias | 0.229 | 0.430 | 0.415 to 0.440 | 0.426 | 5/5 | 5/5 |
| Changing image gain | 0.290 | 0.315 | 0.296 to 0.337 | 0.017 | 0/5 | 0/5 |

The change test requires a score of 0.10 or higher, a gain of 0.030 over Current and improvement for at least 16 of 30 reporters. The timing test also requires a 0.020 gain over each of three controls that summarize, sort or scramble the earlier readings, plus a positive gain on rank change against all three.

**The first draw illustrates the effect.** With smooth errors, Ordered scored 0.430 versus 0.225 for Current. It beat all three controls that hide earlier timing, each scoring about 0.372. Reversing the earlier history at prediction time gave −0.084. The other four draws repeat this comparison with new synthetic cells and errors. These draws measure sensitivity to the simulation seed. They cannot estimate the frequency of such errors in real recordings.

## Does a second recording help?

We gave a reporter's synthetic recordings the same fixed levels and cell identities. We used the history in one recording to score future changes in another. The date-disjoint comparison has 24 directed pairs across nine reporter groups. With independent smooth errors across recordings, Ordered averaged **-0.003**. Sharing half the smooth error variance across recordings raised it to **0.212**. Independent recordings can reveal a problem with short-lived errors, while systematic biases may persist.

## How to reproduce the experiment

Only the [roster](../results/night/catalog/roster.csv) and [history counts](../results/night/spacing/history.csv) come from the real study. Each reporter gets 200 independent fixed levels drawn from a zero-mean normal distribution with standard deviation two. Positions and sizes are synthetic. We match the five- and seventeen-frame history counts and add context cells up to 200. All 24,889 training tracks and 7,308 evaluation tracks have complete synthetic follow-up. The real study lost tracks.

- **Independent.** Add a fresh standard normal error to every reading.
- **Persistent.** Use a stationary Gaussian error with variance one and correlation $0.8^h$ for a separation of $h$ frames.
- **Smooth.** Use Gaussian errors with covariance $0.9\exp(-h^2/50)$ plus independent noise of variance 0.1.
- **Smooth with shared bias.** Keep the same covariance in each recording. Share half of the smooth component's variance across recordings of the same reporter and cell ID.
- **Changing image gain.** Multiply each fixed level by $1+0.03t$ at frame $t$, then add independent standard normal noise.

Each scenario retrains the [same estimator](../src/space_temp/night_change.py) using 85 training and 30 test reporter groups. The simulated errors are illustrative. We did not estimate them from EPIC. These counterexamples show why even a successful forecast of recorded changes would need an independent check before attributing it to biology.

Run after [installation](../README.md#run-the-experiments). No archive download is needed. Add `--seed 45817` to repeat only the first draw. The five-draw run uses seeds 45817 through 45821.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m space_temp.night_null
diff -r results/night/null runs/night/null
python -m unittest discover -s tests -p test_night_null.py
```

[Code](../src/space_temp/night_null.py) · [Tests](../tests/test_night_null.py) · [All scores by seed](../results/night/null/metrics.csv) · [Decisions](../results/night/null/decision.csv)
