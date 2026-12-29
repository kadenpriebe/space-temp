# Can we choose measurements that resolve uncertain rankings?

A high or low estimate can be useful even if its exact value is off. The [frozen score](night-plan.md) asks whether we can rank locations correctly. The previous [learned policy](night-learn.md) mostly valued locations that helped reconstruct an entire image. A measurement that raises every estimate by the same amount changes no ranks. Here we favor measurements likely to distinguish locations with similar predicted protein levels.

## Setting

Preserve both original donors, three sections, full input maps of 22 normalized RNA channels, the frozen donor reference, eight proxy targets, 320 candidate sites, five shared starting sites and ten additional sites. Use the same 32 masks per section per task from seed 13001 and 256 new masks per task from seed 120000003. Compare scattered and contiguous hidden spots separately. We use the *known RNA and positions at the locations to be predicted*. This is a targeted measurement scenario. The previous selectors valued coverage of the candidate pool alone. Include a fixed plan that knows exactly the same target locations to isolate feedback.

Use the same half-strength mixed RNA and position correction from the learned experiment. Only a measured site reveals protein levels, and every measured site gives all eight values. Record results at 5, 10 and 15 sites. Produce all predictions before reading any test outcomes.

## Choosing a site

1. Rank the predicted target spots separately for each protein. Split the sorted spots into ten groups as equal in size as possible, breaking ties by spot order.
2. From the mixed kernel and the sites acquired, compute the conditional covariance between each target spot and each possible next measurement. Keep the same noise penalty of 0.25 throughout. This covariance does not require knowing a candidate's protein values.
3. For every candidate and protein, subtract the within-group mean covariance from each target spot's covariance. Sum the squared differences, average across proteins and divide by the candidate's conditional variance plus the noise penalty. This is the expected reduction of variance **within groups** under this kernel. It is an approximation to a useful change in rankings. Select the largest score, resolving ties by candidate order.
4. **Feedback** recomputes those groups after each measurement using the updated protein estimates. The first choice uses the five starting readings. A **fixed plan** uses the original reference ranks for every decision, even the first. A **shuffled** control permutes the acquired rank errors at each decision, keeping the final reconstruction correct. A **target coverage** control skips grouping and uses total variance reduction over the same target spots.

Also include the original RNA coverage, the mixed-kernel candidate coverage, a random plan, the frozen reference without new readings and the original quarter-strength correction with RNA coverage. Compare where each plan actually measured by counting sites shared with feedback beyond the shared start. Report mean differences paired by mask after averaging proteins, then sections per donor and donors equally.

**Thresholds.** Keep the original 0.010 margin over both RNA coverage comparisons in each original mask type and positive gains in both fresh tests. To attribute a gain specifically to using incoming measurements, additionally require at least 0.002 over the fixed rank plan, shuffled control and target coverage in each original and fresh comparison. To attribute a gain to targeting locations alone, test target coverage against mixed candidate coverage with the same predictor. No secondary comparison replaces the main goal. These are additional masks on familiar tissue.
