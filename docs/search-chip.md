# Does the chip’s own history improve a reference forecast?

The [GSE330414 release](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE330414) measures RNA released into fluid by vascular chips. Each profile pools many cells. We forecast day 7 in one of six experimental chips. For each test, five other chips have finished the run. Two of them shared the test chip’s condition.

**Knowing the condition and having completed reference chips mattered more than extra days of RNA history.** In every fold, allowing earlier measurements led to the same selection as allowing only day 4 alongside reference profiles.

| Inputs | Mean absolute error ↓ |
| --- | ---: |
| Carry day 4 forward | 0.43100 |
| Regression using day 4 | 0.43669 |
| Regression using each day from 1 to 4 | 0.43945 |
| Average of two same-condition day 7 profiles | 0.23274 |
| Selected mixture of reference profiles | 0.23392 |
| Selected mixture with a day 4 correction | 0.23116 |
| Allow earlier history as well | 0.23116 |

The correction improved over the simple same-condition reference on three chips and hurt on three. The small average difference is exploratory. The day 7 comparisons assume historical reference experiments are available. They cannot tell us how to forecast a new condition without references.

## How selection works

Use the [published TPM matrix](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE330nnn/GSE330414/suppl/GSE330414_HUVEC_MPS_timecourse_kallisto_rna_seq_TPM_matrix.tsv.gz). Remove controls 7 to 9 and the Gag-EIF4E entry. Score the 200 most abundant genes selected by average log(1 + TPM) on days 1 to 4 among training chips. Errors are on that same scale and weighted equally by chip. The pooled ridge controls share one coefficient per day across genes. Days 5 and 6 are unused.

Hold out each training chip in turn and repeat panel selection inside the split. Fit five blends of the matching-condition day 7 average and the global day 7 average from training chips. For each blend, try no correction or five strengths of correction based on how much the chip differs from training references. Try day 4, days 3 to 4, days 1 to 3 or days 1 to 4. This makes 105 choices including references. Minimize average inner error. Refit with the five outer training chips. No held-out day 7 value enters the model.

The selection in all six folds put 75% weight on matched references and 25% on the overall mean. It added one eighth of the chip's day 4 deviation from the equivalent day 4 blend. The same small cohort informed the search, so this needs a new batch.

## Reproduce

From the repository root after [installation](../README.md#run-the-experiments), use the commands below. The loader verifies the published matrix against a pinned checksum.

```sh
mkdir -p data
file=GSE330414_HUVEC_MPS_timecourse_kallisto_rna_seq_TPM_matrix.tsv.gz
curl -fL "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE330nnn/GSE330414/suppl/$file" -o "data/$file"
python -m space_temp.sweep_chip --data data --out runs/search/chip
```

[Code](../src/space_temp/sweep_chip.py) · [Per chip](../results/search/chip/chips.csv) · [Summary](../results/search/chip/summary.csv)
