# A forecast has to change a decision

Imagine we have room to keep following **three cell families per microscope field** after hour 24. We want families whose descendants will have a strong ISL1 stain. We used six fields in two human stem-cell wells. That gave each rule 18 slots to spend.

**Five reporter readings found six qualifying families. Tracking plus the current image found four.** Both extra hits came from the second well. This passed the [exploratory rule](night-slots-plan.md) but gives little assurance the difference will hold up.

## Where did those two extra hits come from?

At hour 24, 288 eligible cells belonged to 146 observed families. We [locked the lists](https://github.com/kadenpriebe/space-temp/commit/8aa45f420b53826b4abc1f30cc76a8311a3406e1) in order of predicted ISL1 with no replacement for lost tracks. At scoring time we assigned each cell the average percentile of its registered descendants in the final stain. A hit required an average of at least 0.75 across scored cells in a selected family. Thirty families qualified across all fields.

| Rule | Well 1 hits | Well 2 hits | Hits / 18 | Slots with no outcome |
| --- | ---: | ---: | ---: | ---: |
| Most eligible cells in family | 1 | 1 | 2 | 0 |
| Ordinary tracking | 0 | 3 | 3 | 4 |
| Tracking and current image | 1 | 3 | 4 | 3 |
| Dense signaling history | 1 | 4 | 5 | 0 |
| **Five reporter images** | **1** | **5** | **6** | **3** |
| Five with another family's earlier history | 1 | 4 | 5 | 4 |

The five-image and current-image rules made **11 of the same 18 choices**. Of the seven replacements, three newly selected families qualified and one that was dropped would have qualified. The net gain remained positive after omitting any single field. The dense history missed the required gain of two over each simpler alternative.

## How convincing is six?

- **Chance.** A uniform random choice of three per field would yield 4.25 hits on average. On these exact six fields the chance of six or more hits is **21.9%**. We compute this by counting ways to draw three distinct families per field and combining the six distributions. This comparison conditions on these fields and does not estimate replication across new cultures.
- **Tracking.** Requiring uninterrupted follow-up left only two hits for five visits and one for Current. Ten of the 18 slots for five visits lost all outcomes. Random expectation was 2.54. The five-visit rule failed this stricter check.
- **Budget.** At two slots per field, Current found four and five visits found three. At four slots per field, Current found seven and five visits found nine. The intended budget matters.
- **Measurement.** This cutoff is relative to other cells in the same field. It cannot identify an absolute concentration. ISL1 alone cannot establish fate. The size rule has many tied families and uses a single prespecified random order.

The model rankings and endpoints come from already studied wells. The slot budget is hypothetical. A useful prospective test needs a decision that must happen before the stain, independent recording dates, and actual costs for imaging and following each family.

## Reproduce

After the [forecast setup](night-slots-fit.md), these commands score the lists and compute the chance comparison.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m space_temp.night_slots --data data/teague --score
python -m space_temp.night_slot_random --data runs/night/slots-score/fields.csv
diff -r results/night/slots-score runs/night/slots-score
diff -r results/night/slot-random runs/night/slot-random
```

[Decision](../results/night/slots-score/decision.csv) · [Budget and threshold checks](../results/night/slots-score/summary.csv) · [Field counts](../results/night/slots-score/fields.csv) · [Choices in common](../results/night/slots-score/pairs.csv) · [Random distribution](../results/night/slot-random/distribution.csv) · [Calculation](../src/space_temp/night_slot_random.py) · [Tests](../tests/test_night_slot_random.py)
