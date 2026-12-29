# After the first five readings, is it worth waiting for each result?

The [earlier feedback test](night-boundary.md) studied the original tonsil assay. We will try the same principle on the [other lab's sections](night-paired.md), two tonsil and two lymph node. The target locations are known to all plans. The question is whether a new protein result should change where we measure next.

## Fixed information and budget

Keep the full 22-channel RNA maps, sites, seven processed protein markers and Sprox-trained reference from the [budget experiment](night-budget.md). On each section draw 128 new hidden regions, using seeds starting at 511000007. Hide the quarter of spots nearest a random center. Use the same seeds to draw scattered targets as a secondary check.

All plans share 320 candidate sites outside the targets and the first five readings. Choose ten more, one per step. Each site gives the full panel. Use precisely the earlier external predictor at 15 sites, an equal blend of standardized reference ranks and ranks estimated from the measured sites using the RNA similarity kernel. Keep the noise penalty at 0.25. Resolve all choices and forecasts before reading hidden outcomes.

## Compare the plans

For each protein, rank the current predictions in the hidden region and split them into ten nearly equal groups. Choose the site expected to reduce uncertainty most within groups, using the [original calculation](night-boundary-plan.md). The covariance updates use the locations chosen so far. Break ties by spot order.

| Rule | Which predictions determine the groups? |
| --- | --- |
| Feedback | Use the same predictor as at scoring, updated with all readings so far. |
| Fixed | Always use the original reference. |
| Frozen after five | Use the predictor after the five shared readings. Fix those groups for the ten remaining choices. |
| Shuffled | Update after each reading, randomly reassigning the measured rows among purchased locations for selection only. Use one common permutation across proteins and a fresh permutation per step. |
| Targeted coverage | Skip groups and reduce total uncertainty in the hidden region. |

Include general coverage of the candidate pool, random order, and the uncorrected reference without any protein sites. All 15-site predictions use the correct pairing of readings with sites. Report overlap with feedback among the ten additional sites. On the budget experiment's archived fresh masks, verify 15-site general and targeted scores and the zero-site reference for each section and task.

## Two decisions

Compute mean Spearman correlation over markers in the hidden spots. Weight masks and the two sections in each tissue equally. Report paired differences by section and the number of masks improved after averaging sections.

For each tissue separately, require feedback to beat **each** of fixed, frozen after five, shuffled and targeted coverage by at least 0.002 on the new regional masks, with a positive difference on each section. A gain over fixed alone might come entirely from the shared first five readings. Scattered masks cannot replace the primary comparison. These are additional regions of familiar sections. The two tests are separate from the original Sprox development goal.
