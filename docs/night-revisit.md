# Choosing repeat measurements before seeing them

**The policy has ranked 9,082 nuclei in 45 held-out movies.** It can attempt 2,258 repeat readings at the main budget. This is a forecast of which measurements will help. We have not used any follow-up signals from these movies in the decision.

| What we counted | Development | Reserved |
| --- | ---: | ---: |
| Genes | 85 | 30 |
| Movies | 153 | 45 |
| Nuclei at the start | 30,889 | 9,082 |
| Observable two frames later | 28,837 | Withheld |
| Scorable four frames later | 25,869 | Withheld |

This test starts with **all** nuclei in the initial image. The [five-frame forecast](night-atlas-plan.md) requires an earlier history as well. That is why it has 8,190 eligible test cells. The outcomes overlap. We assess these as two questions about the same reporters.

## How does a policy learn what to measure?

Imagine a training cell whose future brightness is 5. The first model predicts 3 from a snapshot. A second model sees one more reading and predicts 4. The additional reading saved one unit of absolute error. If it had changed the prediction to 2, the value would be negative. These are illustrative numbers.

To produce the training examples we estimate that benefit on genes withheld from **both** forecasting models. The [four validation splits](night-catalog.md) also exclude shared strains and acquisition dates. The policy learns to predict the average benefit from the first snapshot alone. There is no test-time access to the second reading when choosing cells. The [plan](night-revisit-plan.md) specifies how lost tracks count and which alternative plans must be beaten.

The starting predictor and the update model are trained on all scorable development recordings after cross-validation. Each of the fixed model seeds uses two hidden layers with SiLU activation, 10% dropout after the first layer, AdamW and a cosine learning rate schedule. Each batch of 192 cells is drawn with weights that balance genes and then movies within a gene. The update model only receives a single cell's new signal on top of its initial features.

The [decision fingerprints](../results/night/revisit/decisions.csv) bind recording and gene, stage, initial center and scale, cell names, starting features and forecasts, all four complete measurement rankings, and the trained update model weights. Floating point model parameters use their exact 32-bit values. The verification step can therefore be sensitive to processor and library versions.

## Reproduce the decision

From the repository root, with the project installed and single-threaded CPU math, run

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m space_temp.night_revisit --data data/EPIC-2011.zip --out runs/night/revisit
diff -r results/night/revisit runs/night/revisit
```

[Archive](night-epic.md) · [Code](../src/space_temp/night_revisit.py) · [Tests](../tests/test_night_revisit.py) · [Out-of-fold development data by movie](../results/night/revisit/development.csv)
