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
| S (Slovakia, independent check) | 0.9282 | 0.9281 | 0.9251 | −0.0107 | 30 of 103 |
| T1 (Taiwan, China) | 0.9363 | 0.9363 | 0.9297 | −0.0129 | 20 of 93 |
| P5 (Poland, 5 years before) | 0.8538 | 0.9267 | 0.9286 | −0.0005 | 50 of 69 |
| P4 (Poland, 4 years before) | 0.8184 | 0.8733 | 0.8739 | −0.0028 | 50 of 71 |
| P3 (Poland, 3 years before) | 0.8232 | 0.8953 | 0.8928 | −0.0054 | 73 of 73 |
| P2 (Poland, 2 years before) | 0.8355 | 0.9064 | 0.9004 | −0.0109 | 30 of 73 |
| P1 (Poland, 1 year before) | 0.8904 | 0.9324 | 0.9266 | −0.0120 | 15 of 73 |

T1 and P1 to P5 were used while the method was developed. S is the independent check: its sample and
requirements were written down before any model was fitted to it. Three of its four requirements were met (difference in AUC, number of columns, test on later years). The fourth, a gain in AUC from the missing-value indicators, was not: on these data the columns made no difference (Table 4 in `paper_results/tables.md`).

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

downloads the three public data sets and compares them with the files used in the paper:

- *Taiwanese Bankruptcy Prediction* (companies in Taiwan, China), <https://doi.org/10.24432/C5004D>
  (task T1)
- Polish Companies Bankruptcy, <https://doi.org/10.24432/C5F600> (`1year.arff` is task P5, ...,
  `5year.arff` is task P1)
- *Dataset of financial ratios of Slovak companies* (Mendeley Data),
  <https://doi.org/10.17632/j89csb932y.2> (task S). `slovakia` in `ndnit/data.py` links the records of
  the same firm and draws the sample of 10,004 firms, each of them used once

## Reproducing the tables and figures

**From the stored folds (a few seconds).** `paper_results/` holds the results of every outer fold
behind the paper.

```
python summarize.py        # paper_results/tables.md and summary.json
python figures.py          # figures/figure6, 8, 9 and 12 to 16 (Figure 13 needs the data)
```

**From the raw data.** One command per task; one file per outer fold is written to `results/`, and
an interrupted run continues where it stopped.

| Command | Used in |
|---|---|
| `python run.py --task T1` | all tables (T1 has no missing values, so Step 0 adds nothing) |
| `python run.py --task P1 --flags add`, the same for P2 to P5 and S | Tables 6, 7, 9, 10, 12; Figures 6, 12 to 16 |
| `python run.py --task P1`, the same for P2 to P5; for S with `--methods ND` | Tables 6 (original indicators), 8, 11; Figures 12, 13, 15 |
| `python run.py --task P1 --flags only`, the same for P2 to P5 and S | Section 7.3, missing-value indicators alone |
| `python run.py --task S --flags add --out-of-time --methods ND`, then `python temporal.py --results results` | Table 5, later years |
| `python simulate.py --out results` | Table 1; Figures 8 and 9 (one to two hours) |
| `python simulate_margin.py --out results` | Section 5.2, single test at the margin compared with the normal model (five minutes, after `simulate.py`) |
| `python run.py --task P1 --methods ND --radius 0.1` | Section 7.7, sensitivity |
| `python run.py --task P1 --methods ND --radius 0.2` | Section 7.7, sensitivity |
| `python run.py --task P1 --methods ND --no-clip` | Section 7.7, sensitivity |

Then `python summarize.py --results results` and `python figures.py --results results`.

**Supplementary analyses.** These write to `supplement_results/`, which holds the results used in the
paper.

| Command | Used in |
|---|---|
| `python simulate_ranked.py --order estimated` and `--order fixed` | Section 5.3 and Table A2, rankings estimated from each simulated data set and models refitted on the chosen columns |
| `python simulate_pipeline.py --stage calibrate --workers 18`, then `--stage run` and `--stage summarize` | Section 5.3, last setting: the complete procedure, with the ranking of Equation (5) in every inner training part and the random forest of the main experiments; 2000 firms with 10% bankruptcies, loss from keeping 10 columns set to the margin, 1000 data sets (about three hours on 18 cores; `--quick` runs a small version). The plan written before the run is `supplement_results/pipeline/plan_zh.md` (in Chinese), with its checksums next to it |
| `python level_bounds.py` | Section 5.2, lower and upper bounds of Theorem 7 and the exact level under the normal model |
| `python supplement.py temporal --seeds 20261216 20261217 ... 20261225` | Section 7.1, strict split in time: each year is drawn with the labels known by then, and indicators that are constant or more than 30% missing are dropped by looking at 2013–2014 only; ten draws |
| `python supplement.py temporal --sample paper --columns train` | Section 7.1, sample of Table 5 with indicators dropped by looking at the training years only |
| `python supplement.py forest --task S --methods ND`, the same for the other six tasks | Section 7.7, random forest refitted without columns that are constant on the training part |
| `python supplement.py audit` | Sections 6.1 and 7.7, links between healthy and later bankrupt records of S, and ties in recall at 10% |
| `python checks_simulation.py` | Sections 4.2 and 5.3 and Table A3: levels and bounds of Theorem 7, single tests and errors at three thresholds with estimated rankings (seconds, from the stored results of the two simulations) |
| `python checks_outer.py` | Sections 6.5 and 7.6: outer lower bounds of Tables 6, 10 and 12 with c = 1/9 and with c = 1/4, and the level of the outer test for average correlations of 0.10, 0.15 and 0.20 (seconds, from the stored folds) |
| `python diagnostics/shadow.py` | Section 7.7: share of firms without other neighbors along the rankings, and ranks of randomly permuted copies of the columns (about 20 minutes on the GPU) |
| `python diagnostics/shape_check.py` | Section 7.7: small simulation with skewed columns that carry their own information, noise columns, and the earlier design with redundant skewed columns for comparison (seconds) |
| `python checks_folds.py` | Sections 6.1, 7.1, 7.5, 7.6 and 7.7, from the stored folds: stricter critical value, the first 30 or 50 columns in every fold, intervals between rankings, links in the strict split in time, numbers of columns in use |

To rebuild the Slovak record links, `checks_folds.py` needs the 32 original CSV files in
`data/slovakia/` (Mendeley Data, <https://doi.org/10.17632/j89csb932y.2>).
For `temporal`, `--keep-constant` adds `_keep_constant` before `.json`. The default names are unchanged.

`reproduction_paper_all_keep_constant.json` is the run `temporal --sample paper --columns all --keep-constant`,
renamed; it reproduces Table 5 exactly. Folds 0 to 6 of S in `supplement_results/forest/` were also
run with the random-forest ranking (`--methods ND RF`); the paper uses `ND` only. The Slovak data are
needed for `temporal`, `audit` and the forest run on S.

**Time.** On an Intel Core Ultra 7 265F with an NVIDIA RTX 5060 Ti and 16 processes, one outer fold with
all nine rankings took 3 to 4 minutes for P1 and T1; P2 to P4 have more firms and take longer. Most of
this time is spent on fitting the classifiers. The proposed ranking alone, for the largest training set
without missing-value indicators (9374 firms, 63 columns), took 37 s on one processor core and 0.9 s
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
temporal.py              test on later years (task S)
simulate.py              simulation of Step 2 with a known loss
simulate_margin.py       single test at the margin: simulation and normal model
simulate_ranked.py       simulation with estimated rankings and refitted models
simulate_pipeline.py     simulation of the complete procedure: proposed ranking and random forest
level_bounds.py          bounds of Theorem 7 and exact level under the normal model
supplement.py            strict split in time, random forest without constant columns, audit
checks_simulation.py     single tests, thresholds and Theorem 7 from the stored simulations
checks_folds.py          further numbers of Sections 6 and 7 from the stored folds
checks_outer.py          outer bounds with c = 1/9 and c = 1/4 from the stored folds
diagnostics/             ranking diagnostics: permuted copies, firms without other neighbors, skewed columns
summarize.py             tables and all other numbers of the paper
figures.py               data figures of the paper
ndnit/data.py            loading, 0/1 missing-value indicators, nested cross-validation
ndnit/ranking.py         proposed ranking and eight others
ndnit/cuda.py            neighborhood counts on an NVIDIA card
ndnit/noninferiority.py  corrected lower bound and rules for the number of columns
ndnit/models.py          preprocessing, classifiers, performance measures
ndnit/experiment.py      one outer fold
tests/                   unit tests, including a direct version of the ranking
paper_results/           results of every outer fold behind the paper
supplement_results/      results of the supplementary analyses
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
given on the UCI and Mendeley Data pages.
