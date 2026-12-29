# Can learned spatial features outperform fixed RNA averages?

This is another attempt at the [unchanged 22-gene goal](night-plan.md). The first neural comparison here learns how far to combine signals in a spatial graph. An observed RNA pattern can mean something different at the center and edge of a cluster.

## Inputs and splits

Use the same 9,087 spots and eight protein estimates from the [original benchmark](search-links.md). Each prediction can use the same 22 relative RNA abundances across the full image and their relative distances. No absolute position, extra RNA measurement, donor identifier or protein measurement from the test image is allowed.

Hold out a whole donor for evaluation. Repeat with the donors swapped. All model selection stays within the training donor. For one training image, divide it into four quadrants and hold out one quadrant at a time. For two images, hold out one image at a time. Build input transforms and graphs independently within every block. Training and validation weights give each field or quadrant equal influence.

## Selection fixed before fitting

For each source fold, train graph networks with the following settings.

- Input ranks alone or ranks with standardized log RNA values.
- One or two learned rounds of neighbor aggregation. Each round learns separate weights for the spot and two distance-weighted neighbor averages. The two scales are either narrow or broad.
- Two hidden-layer dropout rates and two losses, squared error of standardized protein ranks or one minus their correlation with model outputs. Correlations in the training loss are differentiable Pearson correlations against fixed training ranks.
- Check the same early, middle and late training checkpoints. Average the validation rank predictions of three fixed initializations per setting. Choose a shared rule across proteins by median validation correlation, after averaging validation blocks within each target.

There are 32 configurations before checkpoints. Select the five highest-ranked **distinct configurations** with their best checkpoints from the training donor. Refit each on the entire training donor with three fixed seeds. The primary predictor is their unweighted average of predicted ranks. Never select an architecture or a protein based on the held-out donor. Save the full inner score grid, choices, per-marker and per-donor results.

The pass condition remains a median Spearman score of at least **0.72107289** and higher median scores on both donor folds than the old rank ensemble. Compare the same selected networks retrained with only local features or with neighborhood assignments shuffled within each field. As secondary checks report the best inner configuration alone, a fixed 50/50 rank blend with the earlier five-model baseline, and variation within local tiles. Neither a favorable individual checkpoint nor the wider panel experiment can replace the primary comparison.

The search tests a new approach on known samples. Three seeds measure fitting stability and do not add donors. Even a pass would need independent replication.
