# Feature selection by neighborhood dependency and non-inferiority testing

[中文说明](README_zh.md)

Code and fold results for the paper

> Y. Zhang, S. Wei. *A Feature Selection Method Combining Neighborhood Dependency and
> Non-Inferiority Testing for Corporate Bankruptcy Prediction.* Manuscript, 2026.

The method shortens a list of financial indicators as long as a loss of 0.02 or more in AUC can be
ruled out. It has three steps, all carried out on the training data only:

| Step | What it does | Code |
|---|---|---|
| 0 | Adds a 0/1 column for every indicator with missing values | `ndnit/data.py`, `load` |
| 1 | Ranks all columns by the gain in neighborhood dependency minus the mean supervised redundancy | `ndnit/ranking.py`, `neighborhood` |
| 2 | Tests 50, 30, 20, 15, 10, 8, 5, 3, 2 and 1 columns in this order against all columns and stops at the first failure. A number passes if the one-sided 95% lower bound of the difference in AUC (corrected for overlapping training sets) is above −0.02 | `ndnit/noninferiority.py` |

## Main results

Mean over four classifiers and 20 outer folds. LB is the one-sided 95% lower bound of the difference
between the kept columns and all columns.

| Task | AUC, original indicators | AUC, all columns | AUC, kept columns | LB | Median number kept |
|---|---|---|---|---|---|
| T1 (Taiwan, China) | 0.9363 | 0.9363 | 0.9297 | −0.0129 | 20 of 93 |
| P5 (Poland, 5 years before) | 0.8538 | 0.9267 | 0.9286 | −0.0005 | 50 of 69 |
| P4 (Poland, 4 years before) | 0.8184 | 0.8733 | 0.8739 | −0.0028 | 50 of 71 |
| P3 (Poland, 3 years before) | 0.8232 | 0.8953 | 0.8928 | −0.0054 | 73 of 73 |
| P2 (Poland, 2 years before) | 0.8355 | 0.9064 | 0.9004 | −0.0109 | 30 of 73 |
| P1 (Poland, 1 year before) | 0.8904 | 0.9324 | 0.9266 | −0.0120 | 15 of 73 |

All tables: [paper_results/tables.md](paper_results/tables.md).

## Installation

Python 3.12 or later (the paper used 3.14.6 on Windows 11).

```
pip install -r requirements.txt
python -m unittest discover tests
```

An NVIDIA card is optional. With compute capability 8.0 or higher (RTX 30 series or later) the
neighborhoods are counted on the card through the installed driver; no CUDA toolkit is needed.
Without one, the program uses the processor. The counts are integers and the same in both cases.

## Data

```
python get_data.py
```

downloads the two public data sets from the UCI Machine Learning Repository and compares them with
the files used in the paper:

- *Taiwanese Bankruptcy Prediction* (companies in Taiwan, China), <https://doi.org/10.24432/C5004D>
  (task T1)
- Polish Companies Bankruptcy, <https://doi.org/10.24432/C5F600> (`1year.arff` is task P5, ...,
  `5year.arff` is task P1)

## Reproducing the tables and figures

**From the stored folds (a few seconds).** `paper_results/` holds the results of every outer fold
behind the paper.

```
python summarize.py        # paper_results/tables.md and summary.json
python figures.py          # figures/figure6, 8, 9, 10, 11 and 12 (Figure 9 needs the data)
```

**From the raw data.** One command per task; one file per outer fold is written to `results/`, and
an interrupted run continues where it stopped.

| Command | Used in |
|---|---|
| `python run.py --task T1` | all tables (T1 has no missing values, so Step 0 adds nothing) |
| `python run.py --task P1 --flags add`, the same for P2 to P5 | Tables 3, 4, 6, 7, 9; Figures 6, 8 to 12 |
| `python run.py --task P1`, the same for P2 to P5 | Tables 3 (original indicators), 5, 8; Figures 8, 9, 11 |
| `python run.py --task P1 --flags only`, the same for P2 to P5 | Section 5.2, columns for missing values alone |
| `python run.py --task P1 --methods ND --radius 0.1` | Section 5.6, sensitivity |
| `python run.py --task P1 --methods ND --radius 0.2` | Section 5.6, sensitivity |
| `python run.py --task P1 --methods ND --no-clip` | Section 5.6, sensitivity |

Then `python summarize.py --results results` and `python figures.py --results results`.

**Time.** On an Intel Core Ultra 7 265F with an NVIDIA RTX 5060 Ti and 16 processes, one outer fold with
all nine rankings took 3 to 4 minutes for P1 and T1; P2 to P4 have more firms and take longer. Most of
this time is spent on fitting the classifiers. The proposed ranking alone, for the largest training set
without columns for missing values (9374 firms, 63 columns), took 37 s on one processor core and 0.9 s
with the card.

**Agreement with the paper.** The stored folds were written by the working version of this code. The
version published here was run again on four of them (P1 with `add`, `none` and `only`, and T1) and gave
identical numbers. With other versions of the packages the last digits may differ.

Useful options of `run.py`: `--folds 0 1 2` runs some of the 20 folds, `--workers` sets the number of
processes, `--backend cpu` or `--backend cuda` fixes where the neighborhoods are counted.

## Files

```
get_data.py              download of the data
run.py                   experiment for one task
summarize.py             tables and all other numbers of the paper
figures.py               data figures of the paper
ndnit/data.py            loading, 0/1 columns for missing values, nested cross-validation
ndnit/ranking.py         proposed ranking and eight others
ndnit/cuda.py            neighborhood counts on an NVIDIA card
ndnit/noninferiority.py  corrected lower bound and rules for the number of columns
ndnit/models.py          preprocessing, classifiers, performance measures
ndnit/experiment.py      one outer fold
tests/                   unit tests, including a direct version of the ranking
paper_results/           results of every outer fold behind the paper
```

Names of the rankings in the code: `ND` proposed, `FARNRS` neighborhood dependency only, `CI`
supervised redundancy only, `AUC1` AUC of single columns. The other names are as in the paper.

Each fold contains `orders` (the ranking on the outer training data), `stats` (inner difference from
all columns, standard error and lower bound for each number), `rules` (the number chosen by each
rule), `metrics` (AUC, PR-AUC and recall at 10% on the outer test data), `varies` (columns that are
not constant on the training data) and `config`. For rankings other than `ND` the inner loop stops
once the lower bound reaches −0.03, because smaller numbers can no longer be chosen.

## Other data

Add an entry to `TASKS` in `ndnit/data.py` with the file, the name of the 0/1 label, the options for
`pandas.read_csv`, and an empty list for `altman`. Then call `run.py` with the new name.

## License

The code is available under the [MIT license](LICENSE). The data are not included; their terms are
given on the UCI pages.
