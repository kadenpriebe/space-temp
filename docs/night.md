# When is another measurement worth taking?

**Earlier images can improve a forecast. They helped much less consistently when we had to decide which cells to keep following.** That distinction matters for Space-Temp, a project testing which measurements a future tissue model would actually need.

[Check the 22 primary methods](night-scorecard.md) · [Reproduce the three-slot study](night-replay.md) · [Browse experiments by question](night-index.md)

## A decision we can replay

Imagine a microscope that can follow only three cell families in each field after hour 24. Which families should it follow to find a strong signal for the protein ISL1 later?

In [public movies of human stem cells](night-teague.md), we can replay that decision. Group related cells by their earliest observed ancestor. Train on one recording date and predict the other. Let each model choose three families in each of six microscope fields. Only then look at the later stain. For each linked cell at hour 24, average its descendants’ ISL1 percentiles within the field. A family counts as a hit when the mean across its linked cells reaches 0.75. A family with no result uses a slot and counts as a miss.

![In the 2022 recording, five spaced images found eight high-ISL1 families versus four with the current image or a burst. Requiring a link from every eligible member lowered the counts to four versus three.](figures/night-slots.svg)

These are the [direct measurements](night-burst.md) from two wells on the 2022 test date. The spaced schedule was selected using 2021. Every method still needed ordinary tracking. The [same five images summarized over time](night-slots.md) found six hits. Four of the eight direct hits depended on [incomplete families](night-members.md). With uninterrupted tracking, only two direct hits remained, both in one field. Requiring uninterrupted tracking and a result from every eligible member left one hit for each method.

## Did the advantage travel?

When we trained on 2022 and tested on 2021, the [same four earlier visits](../results/night/reverse-score/grid.csv) gave a better average rank correlation than the burst, 0.304 versus 0.189. But they found **two hits in 12 slots**, one fewer than the burst. This reversal is exploratory because the times were selected using 2021. The [fixed six-hour schedule](night-reverse.md) tied the burst for hits on both dates.

We checked **all 495 schedules** with one current reading and four earlier ones on a two-hour grid. Each count below requires the same schedule to clear the rule in both directions, against the current image and a five-image burst. These schedules share images and outcomes.

| Question | Schedules passing on both dates |
| --- | ---: |
| Did the model [rank individual cells better](night-reverse.md) across three protein stains? | 296 / 495 |
| In a post hoc check, did it [rank families better](night-agreement.md) against the exact ISL1 hit flag? | 110 / 495 |
| Did it find at least two more hits per date without losing a hit in any field? | 12 / 495 |
| Did it both rank the hit flag better and pass the three-slot test? | **11 / 495** |

The ranking rule required an average gain of 0.030 in within-field Spearman correlation and improvement in a strict majority of fields. The selection rule sets a different bar. Among the 110 schedules that ranked the hit flag better, **47 lost hits** against at least one control on one date. [Training directly on useful outcomes](night-yield.md), including families lost to follow-up, also failed to give consistent gains. Both dates are familiar. The capacity limit was simulated.

## What if taking fewer images frees up a slot?

If skipping four earlier reporter images buys enough time to follow a fourth family per field, the [tradeoff changes](night-capacity.md). On 2022, Current then found seven hits in 24 choices versus eight in 18 with spaced imaging. On 2021 both found two. At five slots per field, Current matched the spaced example’s hit counts in every field.

With four slots for Current, only six of 495 three-slot schedules found more hits than both Current and Burst on both dates. None cleared the stricter selection rule. These are hypothetical exchanges. We did not measure how much imaging or follow-up costs.

## What did the other experiments show?

| Data | What improved | What limits the claim |
| --- | --- | --- |
| [Worm embryos](night-atlas-score.md) | Five images reduced brightness forecast error by 5.83% versus a trained snapshot, improving 27 of 30 held-out reporter genes. The model used the mean and spread of previous readings without their order. | [Rank changes](night-change.md) were much harder. [Simulated recording errors](night-null.md) could mimic predictable changes even when true brightness stayed fixed. |
| [Limited repeats](night-dim.md) | Following the brightest quarter gave the best average error at that budget. | It missed every nucleus entering that quarter from below by definition. Spending the whole budget below the brightest quarter reached 34.2% of entrants but raised overall error by 5.77% versus brightest first. |
| [Mouse intestinal organoids](night-curvature.md) | Geometry improved the four-hour forecast on three original movies. | [Shrinking risky corrections](night-support.md) reduced error on each of ten additional movies. A simple average of two readings still won on eight. Only 56 of 112 original eligible tracks had an outcome. |
| [Fixed human tissue](night-position.md) | Aiming at a known region helped with 15 protein sites. RNA and a trained reference improved estimates even at the same locations. | [15 targeted sites beat 30 general sites](night-budget.md) on the original tonsils but lost on both external tissues. These are static spatial maps. |
| [Live signaling and later RNA](night-transcript-score.md) | A signaling movie weakly predicted a panel of 100 genes at 150 minutes. | Average rank correlation was 0.095, close to 0.092 from a single history-calibrated level. |

**Would more training movies help?** On those ten additional recordings, [two training movies from the same condition](night-sources.md) lowered average error by 10.4% versus one. The two-movie model still lost to just averaging the cell’s first and current readings. With all other dates available, adding the mean signed training error to that simple forecast did slightly better than using geometry.

**Would we wait for results between measurements?** In [the external lab’s fixed tissue maps](night-port.md), we first measured five sites. We then compared choosing ten more immediately with choosing one at a time after each result. Waiting changed average correlation by −0.00062 on tonsil and +0.00084 on lymph node. Neither passed the 0.002 threshold. A batch after the first five is a strong control for any claim about feedback.

## What missed the original goals?

None of the [three development targets](night-plan.md) passed. These goals were fixed separately from the exploratory studies above. The [scorecard](night-scorecard.md) records each primary method, including failures.

| Development target | Closest primary result | Required result |
| --- | --- | --- |
| [Protein signals from RNA](night-consensus.md) | 0.71185 median correlation, up from 0.70607 | At least 0.72107289 and improve both donors |
| [Organoid forecast](night-curvature.md) | Error 0.14289 by movie and 0.14404 by date | At most 0.14148 and 0.15135 |
| [Sequential feedback](night-boundary.md) | Gains of 0.00196 scattered and 0.00812 regional against the same predictor | At least 0.010 for both, plus the reference comparison |

## What would justify a new measurement system?

First identify a choice a scientist has to make **before** an endpoint assay is available. If the only goal is the final stain and the choice can wait, that assay may be sufficient.

The replay calls a family a hit relative to the entire stained field. If only three families are measured, that reference disappears. A prospective test needs either a blinded field-wide endpoint or an independently calibrated threshold. Include the cost of that reference.

1. **Does the information help?** On the same fully recorded fields, hide earlier readings from one model. Compare tracking alone, a current image, a late burst and spaced readings. Log each choice before revealing outcomes. All models see cells with the same imaging exposure.
2. **Does the acquisition schedule help?** On independent culture dates, randomize which images are actually taken. Count usable positives per microscope hour, including failed slots. Track damage, overall marker prevalence and whether skipping images really frees another slot.

A gain in the first test alone could mean the added information was too costly to use. A gain only in the second could mean imaging itself affected the cells. Set the smallest worthwhile gain before looking at new outcomes. Even a repeatable gain would leave a separate question about which part of the workflow needs new hardware.

The datasets come from separate experiments. None tracks a living organoid’s RNA, proteins and images together. They motivate a test of repeated measurements. They leave open the value of a combined instrument and of a full multimodal extension of [CONCERT](../README.md#the-model-i-want-to-build).
