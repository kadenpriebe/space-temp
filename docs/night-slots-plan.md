# Would a better ranking change which families get followed?

Imagine a microscope that can keep just **three cell families per field** in view at higher resolution after hour 24. Suppose we want the best chance of capturing families whose descendants later show high ISL1 protein. If we could just wait for the stain before choosing, this particular early forecast would have little value.

We already know how well these models rank all three stains in [these two wells](night-swap.md) and how they compare [across families](night-family.md). A gain in average ordering need not change which families we choose. This exploratory decision test sets the rules before calculating the selections and yields.

## The handoff at hour 24

- Use every family with at least one of the 288 eligible cells. Within each of the six fields, group cells by their earliest recorded ancestor. Use the [frozen predictions](night-swap-fit.md) trained on a separate date. For each family average the predicted ISL1 rank across its eligible hour 24 cells.
- **Primary plan.** Choose the top three families in each field using the five reporter readings at hours 2, 14, 16, 20 and 24 with ordinary tracking. Keep the original model, including its current neighborhood features. Give each family at most one slot. Resolve all cutoff ties by a seeded random order, shared by methods within the field. Publish a fingerprint of every ordered list before computing any yields.
- Compare against ordinary tracking alone, tracking plus the latest image, the dense history, the five-reading model with a nearby family's substituted history, and a simple rule that prioritizes families with the most eligible cells. Report the expected yield under uniform random selection. Keep assignment independent of eventual visibility.

## What a useful slot means

Use the existing endpoint ranks. For each eligible cell take the mean percentile of ISL1 across its registered descendants. Average those values over the eligible cells with measured outcomes in its family. A hit requires this average to reach **0.75**. A selected family with no registered descendants consumes its slot and earns no hit. Record those losses separately. A family with no outcome is not known to have low ISL1.

Report actual hits out of 18 slots, selection overlap, useful additions and missed hits compared with each simple rule. For a lead worth retesting, require **at least two additional hits** over each of Tracking, Current and the family-size rule, no loss in either well against any of those three and a positive gain over the expected random yield. Require strictly positive gains over each of the three after every field omission to call the direction stable. Report the same test for the dense history separately.

Repeat the comparison with uninterrupted follow-up, with thresholds 0.65 and 0.85, and at one, two, four and five slots. These cannot replace the original test. We count families, not cells. The budget and cutoff are design choices. Equal costs for following families of different sizes and the value of a hit have not been measured. The experiment replays existing data, including the effect of missing outcomes. It cannot show that taking additional images would improve retention.
