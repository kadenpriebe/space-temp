# Another forecast in the same organoids

We made **283 forecasts in 13 movies** at approximately hour 12. There were 114 eligible tracks in the original movies, 93 in the ablation group and 76 in the ablation group with palbociclib. Neither prior eligibility nor future visibility is required to enter this roster.

Each movie provides three [practice windows](night-return-plan.md) that end by frame 59. The earliest window reproduced all 182 previously scored tracks across the 13 movies. The shift estimated from earlier mistakes moves every prediction in a movie by the same amount. It can help predict overall brightness even when it cannot improve the order of cells.

| Practice cutoff | Readings used | Practice answer |
| ---: | ---: | ---: |
| 20 | 0 and 20 | 40 |
| 30 | 10 and 30 | 50 |
| 39 | 19 and 39 | 59 |
| **New forecast at 59** | **39 and 59** | **79, held back** |

Each fingerprint records the ending positions at frame 59, the normalizing median and nine candidate predictions. We test that changing later intensities and severing links after the cutoff cannot alter the fingerprints. The original curated trajectories may still reflect the whole movie. The latest practice answer is also the current reading. Measurement noise alone may relate it to a later error.

After the [organoid downloads](night-reliability.md#reproduce), run

```sh
python -m space_temp.night_return --training data/tracks --data data/perturbations
diff -r results/night/return runs/night/return
```

[Code](../src/space_temp/night_return.py) · [Tests](../tests/test_night_return.py) · [Practice windows](../results/night/return/history.csv) · [Prediction fingerprints](../results/night/return/predictions.csv)
