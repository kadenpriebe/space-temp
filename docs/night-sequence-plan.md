# Can a model use the changing neighborhood of a tracked cell?

A cell can sit near a cluster of bright neighbors and later move away. A model that processes the local map at each time point could use that change to correct a forecast. We will test this idea using the existing [CONCERT neighborhood layer](../src/space_temp/concert_niche.py) followed by a recurrent neural network.

## Frozen comparison

The first test keeps the original three movies, 56 tracks, 4-hour forecast and [thresholds](night-plan.md). The primary model sees the tracked cell and its five closest measured positions at each of the first 21 frames. It predicts a correction to the mean of the first and current brightness. Its mean absolute error must be at most 0.14148 with a whole movie held out and 0.15135 with an entire date held out. All training windows come from the other recordings allowed in that split. No additional movie may enter this primary test.

The second test asks whether the approach travels across sessions. Pool the original and [additional movies](night-holdout.md) for training, always excluding the evaluation session. Use the two original dates, seven ablation dates and one group for all WKS220 movies. Report the original series, the ablation series and WKS220 separately. A benefit in one series need not transfer. All parts of this experiment are exploratory because earlier analyses used these movies.

## Models

- **Spatial sequence** is the primary model. For every frame, give the neighborhood layer the center cell and an inverse-distance-weighted average of neighboring measurements. Use 3D physical positions. The signals are reporter brightness divided by the movie's cutoff median, sampling volume relative to the current frame, and imaging depth. Feed the encoded neighborhood and local signals to a gated recurrent unit. Its final state predicts a brightness adjustment.
- **Cell only** replaces the neighborhood average by the cell itself. The architecture stays fixed.
- **Reassigned neighbors** permutes the summaries within each frame before attaching them to the tracked cells. Real cells and their labels remain paired.
- **Two frames** uses only the initial and current snapshots with spatial context.
- **Scrambled middle** preserves the endpoints and randomly permutes the 19 intermediate frames jointly within a movie window. It includes the same measurements as the spatial sequence.

Use the same architecture, loss and training schedule for the five models. Fit eight fixed seeds and average forecasts without selecting among them. Report variability over seeds separately from variation across movies. Compare against using the latest reading and averaging the two endpoints. Judge the incremental value of spatial context against the cell-only model. Judge the value of dense history against the two-frame model. If all models improve together, this does not establish that a spatial or temporal feature caused the gain.

## Data boundaries

Training uses windows starting every two frames up to frame 60 within a training movie, requiring 20 intervals of history and 20 further intervals to the target. Use a continuous unbranched track and valid signal at the required frames. Sample training sessions equally, then movies within sessions, then windows and cells within movies. Overlapping training windows increase the number of examples without increasing the number of biological replicates.

Evaluate only the forecast starting at frame 0 in each test movie. Keep the earlier cohort and scores as regression checks. Compute features, including neighbors and normalization, before following any tracks past the cutoff. Exclude held-out movies from training and use no held-out losses for stopping. The track assignments themselves were curated from dense movies. This test cannot simulate losing track identity in a truly sparse experiment.
