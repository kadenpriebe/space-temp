# Reserve imaging slots before checking the stains

We assigned all **146 families** represented by 288 eligible cells at hour 24 to an ordered list within each of six fields. Each [rule](night-slots-plan.md) reserves three slots per field. Slots are never reassigned if a selected family later disappears.

The six rules use family size, ordinary tracking, current SMAD4 with tracking, five scheduled readings, dense history, or the five-reading forecast using a locally matched family's earlier history. The last four all have ordinary tracking. We first verify the [cell-level fingerprints](night-swap-fit.md). A common random order seeded at 534821 breaks ties in a field. The new fingerprints cover the entire list for each method, including family sizes, order and scores. No terminal outcomes are needed to assign the slots.

The earlier [family comparison](night-family.md) averaged across three proteins. This decision is about high ISL1 alone. Neither better ranking of every pair nor better prediction of another protein guarantees more useful selections.

## Reproduce

After [data setup](night-teague.md), run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m space_temp.night_slots --data data/teague
diff -r results/night/slots runs/night/slots
```

[Code](../src/space_temp/night_slots.py) · [Tests](../tests/test_night_slots.py) · [Locked selection lists](../results/night/slots/predictions.csv)
