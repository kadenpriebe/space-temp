# Reproduce the three-slot study

**One command runs the measurement and selection checks on two public human stem-cell recordings.** The study asks whether more images help a scientist choose three families to keep following in each microscope field.

After the [Python setup](../README.md#run-the-experiments), run from the repository root on the experiment branch.

```sh
python -m space_temp.night_replay --data data/teague
```

The first run retrieves two [pinned Teague files](night-teague.md), about 65 MB combined, if missing. It checks each file and retains the inputs for offline use. The command launches each stage with a single numerical thread. Outputs go into a temporary directory. The checked-in result folders stay untouched. Allow several minutes on CPU.

| Stage | What to look for |
| --- | --- |
| [Inputs](night-teague.md) | The live cell has a record that can be followed to a later stain. |
| [Three slots](night-slots.md) | Hold the budget fixed. Count lost choices. Calculate the chance of six or more hits by random selection. |
| [Spaced or recent](night-burst.md) | Hold the reporter image count fixed. [Require all family members](night-members.md) as a sensitivity check. |
| [Reverse the dates](night-reverse.md) | Fit on each date separately. Check the same 495 schedules on each other date. |
| [Match the ranking target](night-agreement.md) | Change the score to the exact hit flag used for selection. |
| [Earlier images or another slot](night-capacity.md) | Let the model with fewer images choose additional families. |
| [Train for the choice](night-yield.md) | Include families without an observed outcome when fitting a new prediction model. |

The expected final line is `45 CSV files matched the published results byte for byte.` We verified it from a clean source export using a second copy of the input files. The runs use the repository's fixed earlier schedule and forecast fingerprints as checks. They do not repeat every historical schedule search. Raw data, predictions for individual cells and tracking records stay local.

A disagreement stops the command at the failing stage. Compare the Python and library versions with the [pinned environment](../constraints.txt) and check the stage's linked methods before interpreting a difference. Byte equality is stricter than equality of scientific conclusions.

[Runner](../src/space_temp/night_replay.py) · [Tests](../tests/test_night_replay.py)
