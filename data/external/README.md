# External datasets

The raw datasets are not redistributed here. They are needed only to retrain the circuits and to run the
raw-feature classical baselines (`scripts/20_analysis/cc_s5_raw_classical.py`). Every table and figure of
the paper can be regenerated without them, from the stored files in `results/`.

## Files and layout

All three datasets come from the UCI Machine Learning Repository. The loaders read the folder named by the
environment variable `AIMLAB_DATA_ROOT` and expect this layout below it:

```
$AIMLAB_DATA_ROOT/
  external/
    uci_350/default_of_credit_card_clients.csv
    uci_94/spambase.data
    uci_159/magic04.data
```

| Dataset | UCI id | File read by the code | Rows | Features | Positive class | SHA-256 |
|---|---|---|---|---|---|---|
| Default of Credit Card Clients | 350 | `uci_350/default_of_credit_card_clients.csv` | 30,000 | 23 | default next month, 6,636 rows (22.1%) | `88bd2bd25327b52af2148b7437740aca427aaf8f0e52ad782ee8bbae44b509bd` |
| Spambase | 94 | `uci_94/spambase.data` | 4,601 | 57 | spam, 1,813 rows (39.4%) | `b1ef93de71f97714d3d7d4f58fc9f718da7bbc8ac8a150eff2778616a8097b12` |
| MAGIC Gamma Telescope | 159 | `uci_159/magic04.data` | 19,020 | 10 | hadron `h`, 6,688 rows (35.2%) | `e9314b7ebd4b4b59a3b3d65f7316663963777b16a46786877651dbbaa640b36a` |

Dataset pages: `https://archive.ics.uci.edu/dataset/350`, `https://archive.ics.uci.edu/dataset/94`,
`https://archive.ics.uci.edu/dataset/159`. The files used here were downloaded on 2026-11-09 (ids 350 and 94)
and 2026-11-20 (id 159). No row was removed and no value was imputed; none of the three files has missing
values.

## Notes per dataset

**Default of Credit Card Clients.** UCI ships a spreadsheet, `default of credit card clients.xls`
(5,539,328 bytes, SHA-256 `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`). The code reads a
CSV made from it once. The first line of the CSV is the second header row of the sheet,

```
ID,LIMIT_BAL,SEX,EDUCATION,MARRIAGE,AGE,PAY_0,PAY_2,...,PAY_AMT6,default payment next month
```

followed by 30,000 data rows. The loader drops `ID` and uses `default payment next month` as the label.
A conversion along these lines gives the same table (it needs the `xlrd` package):

```python
import pandas as pd
df = pd.read_excel("default of credit card clients.xls", header=1)
df.to_csv("default_of_credit_card_clients.csv", index=False)
```

The checksum in the table belongs to the file written on Windows (CRLF line ends). A file written on another
platform holds the same values and has a different checksum.

**Spambase.** `spambase.data` has no header; the last column is the label.

**MAGIC Gamma Telescope.** `magic04.data` has no header; the last column is the class (`g` gamma signal,
`h` hadron background). The file is sorted by class, so every split is stratified and shuffled. The note in
`magic04.names` states that the share of `h` events in the file is lower than in real observations.

## Splits

Each seed draws a stratified train / dev / calibration / test split
(`scripts/10_experiments/cc_core.py`, `run_spambase.py`, `cc_third_dataset.py`). Standardization and PCA
are fitted on the training rows only.

| Dataset | Qubits (PCA components) | Train | Dev | Calibration | Test |
|---|---|---|---|---|---|
| Default of Credit Card Clients | 12 | 6,000 | 2,000 | 10,000 | 12,000 |
| Spambase | 8 | 1,601 | 500 | 1,500 | 1,000 |
| MAGIC Gamma Telescope | 8 | 4,000 | 1,500 | 6,000 | 7,520 |
