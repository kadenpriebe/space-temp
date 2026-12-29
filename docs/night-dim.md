# What do we miss by revisiting the brightest nuclei?

**The best choice depends on whose forecast matters.** At a budget of one repeat per four nuclei, brightest first gave the lowest average error. It spent zero readings on nuclei that later entered the brightest quarter. Reserving all slots for initially lower-ranked nuclei helped on those entrants but raised overall error by **5.77%**. A follow-up check suggests that reserving the slots explains most of the gain.

## What did we measure?

We replayed the [EPIC movies](night-epic.md) used in the [original comparison](night-revisit-score.md). Starting at the first frame with at least 200 named nuclei, we chose a quarter of them to revisit two frames later and forecast brightness four frames after the start. Only a nucleus with a successful repeat can update its forecast.

An **entrant** starts outside the brightest quarter and finishes in the brightest quarter of tracks still scorable in that movie. This makes zero entrant coverage automatic for brightest first. The new rule excludes the brightest starting quarter, then chooses nuclei whose signal differs most from the average of their four nearest neighbors, using the original brightness transformation. All choices use the first image. The entrant label appears only in scoring.

| Repeat rule | All tracks | Initially lower | Entrants | Entrants selected |
| --- | ---: | ---: | ---: | ---: |
| No repeats | 0.58700 | 0.48781 | 0.97446 | 0% |
| Brightest first | **0.54621** | 0.48781 | 0.97446 | 0% |
| Learned priority | 0.54897 | 0.48560 | 0.96303 | 11.8% |
| Local contrast | 0.55611 | 0.47797 | 0.94533 | 19.6% |
| Spatial coverage | 0.56668 | 0.48223 | 0.94242 | 27.2% |
| Random across all | 0.57237 | 0.48186 | 0.94597 | 24.9% |
| Contrast among initially lower | 0.57771 | **0.47556** | **0.93506** | 34.2% |
| Random among initially lower (post hoc) | 0.58100 | 0.47990 | 0.93655 | 33.1% |
| Repeat every nucleus | 0.52805 | 0.46383 | 0.85971 | 100% |

The three error columns report mean absolute error in units of the starting interquartile range. Lower is better. Bold marks the lowest error at the fixed budget. We average errors and selection fractions within each movie, then equally across movies for the same reporter, then equally across reporters.

## Did the new rule pass?

The [published plan](https://github.com/kadenpriebe/space-temp/commit/eb364519381d0ed1b2d4944174bcfd44afc4fb02) set two tests on previously studied recordings.

- **Entrant error passed narrowly.** The reduction was 1.12% of the no-repeat entrant error against random and 4.04% against brightest first. Both exceeded the 1% goal. The new rule beat random on 16 of 30 reporters, the smallest possible strict majority.
- **Overall error missed.** The increase from 0.54621 to 0.57771 was 5.77% of the brightest-first error. The limit was 1%.

## Does local contrast explain the gain?

Two **post hoc** checks qualify the result. Picking randomly from the same initially lower group gave entrant error **0.93655**. Prioritizing contrast within that group gained only 0.15% of no-repeat error and won on 14 of 30 reporters. Omitting one reporter at a time, the gain against unrestricted random ranged from 0.37% to 1.30%. Removing `tbx-9` produced the smallest gain and reversed the comparison with random selection in the lower group.

The evidence supports testing whether to reserve some readings for initially lower-ranked nuclei. It gives little reason to favor a specific ranking within that group for forecasting entrants. A higher relative rank can result from changed tracking, a changed comparison pool or measurement noise. The experiment scores brightness error among eventual entrants. It cannot establish that we can identify them in advance or detect new gene activation. Counting slots also assumes a microscope can revisit individual named nuclei at equal cost.

## Who counted?

- Of 9,082 initial nuclei, 6,824 started in the lower group. Continuous tracks with a final reading left 7,391 scorable nuclei, including 5,588 initially lower and 785 entrants. All three groups had observations in 44 of 45 movies and all 30 reporters.
- Each fixed-budget rule attempted 2,258 repeats. The new rule obtained 2,055 and selected 268 eventual entrants. Lost readings used a slot. We rounded each quarter down and broke brightness ties by cell name. Ties crossed one initial and two final cutoffs.
- The random comparisons average the absolute errors with and without a repeat, weighted by each nucleus's selection probability. For a movie with N starting nuclei and K slots, the probability is K/N across all nuclei. For the post hoc check it is K/(N − K) among initially lower nuclei and zero elsewhere. Fractional random counts are expectations.

## Reproduce

The run rebuilds the [frozen priorities and models](night-revisit.md), verifies their fingerprints before scoring, and checks the original quarter-budget results movie by movie. From the repository root, run

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m space_temp.night_dim --data data/EPIC-2011.zip
diff -r results/night/dim runs/night/dim
python -m unittest discover -s tests -p "test_night_dim.py"
```

[Plan](night-dim-plan.md) · [Code](../src/space_temp/night_dim.py) · [Tests](../tests/test_night_dim.py) · [Decisions](../results/night/dim/decision.csv) · [Summary](../results/night/dim/summary.csv) · [Post hoc checks](../results/night/dim/posthoc.csv) · [Track counts](../results/night/dim/coverage.csv) · [Attempts](../results/night/dim/attempts.csv) · [Movies](../results/night/dim/movies.csv) · [Reporters](../results/night/dim/genes.csv)
