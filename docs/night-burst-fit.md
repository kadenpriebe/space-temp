# Five spaced observations or the last 40 minutes?

The [planned comparison](night-burst-plan.md) uses the same training date, ten-minute time grid, test cells, model and current image. The only change is when to obtain four previous SMAD4 reporter readings. Ordinary tracking is still required throughout the movie.

| Schedule | Four previous observations | Current | Complete among 288 test cells |
| --- | --- | --- | ---: |
| Spaced | Hours 2, 14, 16 and 20 | Hour 24 | 285 |
| Burst | 40, 30, 20 and 10 minutes earlier | Hour 24 | 288 |

We filled four missing earlier observations in the spaced schedule using field medians at those frames. We checked that removing all unscheduled earlier reporter values left the inputs unchanged. These repeated readings have real time between them. A burst may capture recent biological changes and correlated measurement errors.

We reproduced the previous 35 model fingerprints including all [32 random schedules](night-visit-fit.md) and the prior Current and five-visit family lists. Two burst versions bring the total to 37 models and 222 ranked lists across six fields. The primary comparison feeds the four earlier values directly into the model. The other version interpolates them into time intervals, as in the original [three-slot test](night-slots.md).

## Reproduce

After [input setup](night-teague.md), run

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m space_temp.night_burst --data data/teague
diff -r results/night/burst runs/night/burst
```

[Code](../src/space_temp/night_burst.py) · [Tests](../tests/test_night_burst.py) · [Predictions](../results/night/burst/predictions.csv) · [Selection lists](../results/night/burst/choices.csv) · [Availability](../results/night/burst/availability.csv)
