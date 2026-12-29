# Is the geometry correction too simple?

A [two-variable linear correction](night-time.md) improved the original fluorescence forecast. The fitted effects of imaging depth and spacing implicitly held across the full range of the movie, including unusually deep cells and isolated positions. We will test whether allowing effects to flatten or change sign improves predictions.

This is a new development hypothesis on familiar recordings. Keep the original 56 scored trajectories from three movies and the same losses. No other recordings enter training. The target is the reading at hour 8 divided by median brightness in the hour 4 frame. The only primary forecast starts at the average of hours 0 and 4 and adds a kernel ridge correction. We do not estimate cleaner endpoints from surrounding frames.

## Fixed rule

- Use mean depth over the 21 available frames and change in distance to the nearest measured position between hours 0 and 4. Compute all geometry with [the earlier loader](night-reliability.md). No other covariates. Give every training movie equal total weight. Standardize with training moments alone.
- Begin with a linear kernel on the two standardized numbers and a constant intercept, reproducing the linear comparison with ridge penalty 0.5. Add one Gaussian similarity kernel on the pair of features. Average equally over three widths of 0.75, 1.5 and 3 standardized units, and three kernel weights of 0.25, 1 and 4. Keep penalty 0.5 fixed and refit each of the nine models separately. **Only the unweighted mean of all nine corrected predictions is tested against the goal.**
- Repeat the original by-movie and by-date splits. The same primary rule must reach mean absolute error of at most 0.14148 by movie and 0.15135 by date. Report both numbers, individual movie results and an additional fixed transfer check on all 17 scorable recordings from the other experiments. Keep different conditions and WKS220 separate.
- Diagnostic controls are the original linear fit, the mean without a correction, persistence, each kernel setting separately, the ensemble without the linear effects, and a version trained on the same inputs with random permutations of future residuals within each training movie. No control can replace the primary rule.

The features may reflect optical and tracking artifacts. A better score would not identify their biological origin. A reversal on additional conditions would limit transport to new experiments.
