# If we revisit bright cells, what do we miss?

In the [EPIC repeat study](night-revisit-score.md), repeating the brightest quarter of nuclei recovered about 69% of the improvement in overall brightness error from repeating every nucleus. A different goal is to predict cells that will become bright. Here we test whether the best choices change when we care about that group.

## Use the original predictions and budget

Start at the first frame with at least 200 named nuclei. Reuse the exact published [forecast and priority fingerprints](night-revisit.md) and both trained predictors. Spend one repeat at frame +2 on each selected nucleus and forecast brightness at +4. The primary budget is one repeat per four initial nuclei, rounded down in each movie. Keep the same 30 reporter genes and scoring units. Lost repeats consume slots. These results are exploratory on familiar recordings.

- Keep the original no-repeat, full-repeat, brightest, learned, contrast, coverage and exact uniform random controls.
- Add a fixed plan that ranks nuclei by absolute local contrast, as before, **excluding the brightest initial quarter**. Take the first available nuclei until the same budget is used. Use the original stable order for ties.
- At the start, classify the brightest floor(N / 4) as high. All other starting nuclei form the **initially lower group**. An **entrant** starts in the lower group and finishes in the top floor(M / 4) of the M scorable tracks in its movie at +4. Use stable descending order by final recorded brightness with cell name for ties. This is a relative rank change. Lost tracks and a changing comparison pool can affect it.

## What counts as useful?

Score the absolute forecast error among all scorable tracks, the initially lower group and the entrants separately. Average within movie, then equally within reporter, then equally across reporters with results. Count missing groups and report each denominator. Also report the fraction of each group selected at the start. For random selection use the exact expected error and selection rate. Never use an entrant label to choose a repeat.

The new plan must lower entrant error by at least 1% of the entrant no-repeat error against random and against brightest-first, and improve on random in a strict majority of evaluable reporters. Separately, require overall error no more than 1% above the overall brightest-first error to call it a close substitute. Report both decisions. Aggregate gains cannot show that we detected a new biological program. A high final rank could reflect observation error or loss of other tracks.
