# Can a known region be predicted with half as many new measurements?

The [ranking experiment](night-boundary.md) suggested that knowing which region we care about is more useful than choosing sites in response to protein measurements. We now test whether a fixed plan tailored to the target region can match twice as many measurements placed for general coverage. This measures the number of observations in a replay. We have no information about financial costs.

## Preserve the setting

- **Original assay.** Use the same two Sprox-seq donors and three sections, eight protein proxies, frozen donor reference and half-strength mixed correction as before. The selection kernel averages the physical and RNA profile kernels equally. Repeat the 32 original masks starting at 13001. Check that both plans reproduce their earlier 15-site scores.
- **Different assay.** Use the [separately measured protein panels](night-paired.md) and the same source-trained reference as in the [blend experiment](night-blend.md). Give the reference and local predictions equal weight, after standardizing their predicted ranks separately. Keep that study's RNA profile kernel for both plans, on two tonsil sections with seven markers. Repeat the same 128 original masks starting at 20261229. Check the general coverage result against the archived equal blend at 15, 30 and 60 sites. Keep two lymph node sections separate.
- **New location masks.** For each study add 128 masks per section per test starting at seed 170000003. Familiar images and potentially related specimens limit any claim of independent replication. Never average the scores of the different assays.

## Two preplanned paths

Use the original RNA map and spot coordinates. Reserve one quarter of the sites as one contiguous region, or as scattered locations. Both plans have the same 320 candidate sites outside the target set, and share the first five sites. Each path is decided before any new measurements arrive.

1. **General** picks the next candidate that would most reduce total posterior variance over the candidate pool.
2. **Targeted** computes this reduction over the locations to be predicted, with exactly the same kernel and penalty of 0.25.

For each plan predict at 5, 10, 15, 20, 30, 45 and 60 measured sites per image. Each site provides every target marker. Keep candidate measurements and scoring labels separate. Also record whether the targeted plan tends to select sites closer in physical space to a target spot. Distance is measured in units of typical spot spacing. Use rank correlation per marker over target spots and average equally over markers, masks and donors, averaging images within a donor first.

## The decision

The primary comparison is **15 targeted against 30 general sites on new regional masks**. Call it a useful reduction for an assay only if all four conditions hold.

- The donor-balanced deficit is at most 0.002 correlation points.
- Neither donor or external section loses more than 0.005.
- Targeting beats general coverage by at least 0.002 at the same 15-site budget.
- Using 30 general sites improves on the frozen zero-site reference by at least 0.010, so there is something worth recovering.

Report one decision per assay, with lymph nodes as a separate check. Report the same comparison on scattered masks and the full budget curves. No other budget or mask can substitute. These margins are practical research choices. Passing them is not a statistical equivalence guarantee.
