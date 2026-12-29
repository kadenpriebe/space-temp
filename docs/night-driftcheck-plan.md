# Can a correction to the latest reading survive another recording session?

In the [return experiment](night-return.md) one secondary control looked promising. Take the latest brightness and add half the average of its earlier signed errors in the same movie. This shifts the whole movie by one amount. It helps only if the direction and size of the earlier errors carry forward.

The nine WKS220 fields come from a single additional acquisition code. We have already seen early outcomes at frame 40 in seven of them. We have not evaluated targets at frame 79. These recordings have different interventions and may differ in their readout. Treat them as a stress test. A successful test here could not establish generalization across experiments.

## Test on the nine fields

Use the same [practice cutoffs](night-return-plan.md) of 20, 30 and 39 and the same forecast from frame 59 to 79. Rebuild the roster using valid observations at frames 39 and 59 and unique continuous links between them. Include every field even when no practice window or forecast is available. Use the median at frame 59 over all valid measured positions as the unit. Score only uniquely tracked outcomes. Keep the three conditions separate.

- **Primary** adds half the average practice error for Current to the reading at 59. Each practice error is the median difference between the later and current readings on valid tracks, in units of the median at the practice cutoff. Average available windows, or use zero if all are missing.
- **Current** carries the reading forward. **Other field** uses the mean practice error of other fields in the same condition with at least one practice window, halved. Fall back to Current if none qualify. This control asks if one field within a session benefits from keeping its own history.
- Report the unadjusted two-reading average, the corrected two-reading average and a version of Primary excluding the practice answer at frame 59. That last control guards against sharing the current measurement with the most recent practice error.

Require at least two scored fields in every condition. Average absolute errors within field, fields within condition and conditions equally. Require 5% lower error than both Current and Other field, a gain over Current in each condition and an improvement over both controls when weighting all tracked cells equally. Also report equal-field weights, and the sensitivity of the comparison to dropping individual fields. No replacement of a missed test with the best control. Freeze the forecast fingerprints before resolving targets.

This challenge concerns a **shared change** in brightness. A better common correction tells us nothing about relative differences between cells or mechanisms of signaling.
