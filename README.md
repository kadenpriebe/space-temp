# Space-Temp

**Which measurements help us predict a living cell’s future?**

https://github.com/user-attachments/assets/b34ec7a2-c289-4aa2-a849-51e4cdc84d84

Unmute for narration · [HD video with chapters · 18:29](https://space-temp-video.kaden-priebe.chatgpt.site/) · [Worked example](docs/figures/cell-194132.png) · [Research guide](RESEARCH.md)

## Follow one cell

A fluorescent sensor recorded ERK activity in human mammary cells every six minutes. The yellow row follows cell A.

![The heatmap shows 415 MCF10A cells across 150 frames. Cell A’s signal spikes twice, then rises with the rest of the well.](docs/figures/erk-history.png)

## Predict the final protein stain

We tested ridge regression on **71,452 cells**, holding out one plate at a time. The model underestimated cell A’s c-Jun level.

![Cell A’s predicted standardized rank was +0.095 against a measured +1.244. Adding one final reading raised the reduction in seven-protein mean squared error from 3.24% to 4.36%.](docs/figures/protein-forecast.png)

## Check the cell’s identity

Across **53,743 starting cells**, four hourly steps cut disagreement with reference tracks from **18.73% to 3.93%**. Prediction error on the original cells fell **0.68%**.

![One four-hour jump links A to B. Three extra position measurements let the tracker follow A through all four hours.](docs/figures/cell-tracking.gif)

Exploratory reanalysis of [Ram et al.](https://doi.org/10.1038/s41467-025-58348-7) · [Source data](https://doi.org/10.6084/m9.figshare.27047617.v1) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Other experiments

[Tonsil protein maps](docs/benchmarks.md) · [Mouse organoid forecasts](docs/temporal.md) · [Run both](RESEARCH.md#run-the-experiments) · [Results](results/)
