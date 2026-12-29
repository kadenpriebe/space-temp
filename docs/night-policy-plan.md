# Can a model learn where to measure by checking its own mistakes?

A lab has an RNA map of the current section, a frozen predictor from another donor and a budget of 15 sites per image. At which sites does the predictor tend to be wrong? Errors might cluster in physical space, occur among similar RNA profiles or follow similar predicted protein profiles. A feedback strategy can change its guess after each panel comes in. A fixed plan cannot.

## Decision rule before scoring

Use the [second-round targets](night-plan.md), the [original reference and quarter correction](search-calibration.md), the original 32 pairs of masks, and 256 new pairs beginning at seed 780001. Repeated masks sample locations on the same three sections from two donors. They do not increase the number of biological replicates.

Begin with five common random sites. For each additional site, compare four rules.

1. **Coverage** uses the earlier RNA similarity rule and serves as the primary comparator.
2. **Equal mixture** gives equal weight to spatial proximity, RNA similarity and predicted protein similarity. This batch can be planned before the first measurement.
3. **Feedback** uses measured errors to update the weight of each rule after every new panel. This is the single primary challenger.
4. **Shuffled feedback** scrambles the correspondence between sites and observed errors when choosing a location. Use correctly paired readings for all predictions.

The prediction model is the same across rules. Estimate rank errors from the sites acquired so far. Fit the original kernel regression separately under all three similarity rules. Weight their corrections by the relative evidence for each rule per protein, then add a quarter of the weighted correction to the original reference ranks. Also score the earlier RNA-only correction for every acquisition rule.

### Exact weights

Use the original profile and position kernels. For predicted proteins use an exponential kernel of squared Euclidean distance between frozen rank vectors with denominator equal to the median squared distance in the candidate pool. For each kernel K evaluate a zero-mean Gaussian working likelihood on the observed rank errors, with covariance 0.04 × (K + 0.25 I). The implied variance of 0.05 approximates the variance of differences between two uniform ranks correlated at 0.7. This is a scoring heuristic. No calibration of posterior probabilities is assumed.

Use equal prior weights. For the acquisition score average each kernel's weight over the eight proteins. Choose the spot maximizing the weighted average reduction in total variance across the candidate pool. Use the same variance formula as the original coverage comparator. This objective uses no scoring outcomes or labels from unpurchased sites.

### Evaluation

Use mean Spearman correlation across targets, masks and images within donor, then equally weight donors. Report scattered and held-out-region tests separately. The feedback strategy with the mixture predictor must beat both the coverage comparator with the same predictor and the original coverage predictor by at least 0.010 at 15 sites under each mask type on the original masks. Check the sign on fresh masks against both comparators. Also compare against the equal mixture and shuffled control to interpret any gain. A change shared by all rules using the mixture predictor would support better reconstruction, without establishing the need for feedback.

Record learning curves for 5, 6, 10, 15, 30 and 60 sites. The larger budgets are secondary. Model weights and acquisition decisions must be computed before access to hidden scoring labels. Save aggregate scores and paired comparisons. Report losses with the same prominence as wins.
