# ECE 3405 course project: PV power prediction

This project solves five problems on the "Further Consolidated Data, HnL.xlsx"
workbook: classification, regression, dimension reduction, semi-supervised
learning and transfer learning. Every reported number is in `results/results.csv`.
Each row carries the git commit that produced it.

## Report
The video and the written report are located in the /report folder.

## Setup
I tested the code with Python 3.15.2 on macOS (Apple M2, CPU only).
`requirements.txt` pins the exact package versions.
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .            # makes `pv` and `configs` importable from scripts/
```
Put the workbook at `data/Further Consolidated Data, HnL.xlsx` (inside the repo)
or at `../data/` (next to the repo). `pv.data.DEFAULT_XLSX` looks in both places.

## Check the data and the pipeline
```bash
pytest                        # 18 tests of the pipeline rules, on a synthetic workbook
python scripts/check_data.py  # headers, sky-label leak check, sheet shapes, split sizes (~20 s)
python scripts/save_splits.py # writes the exact train/test row indices to results/splits.csv
```

## Run each problem
Each runner appends rows to `results/results.csv`. Commit before you run, so the
rows carry the right git hash.

The times below are for the M2, with 3 seeds in parallel processes and
`OMP_NUM_THREADS=2`. The whole pipeline takes ~33 min (`results/times.txt`).
The runners that take `--seeds` can run one process per seed:
`for s in 0 1 2; do python -u scripts/<runner>.py --seeds $s > results/<name>_seed$s.log 2>&1 & done; wait`

| Problem | Run | Time | Figures and tables |
| --- | --- | --- | --- |
| P1 classification (sky label, power terciles) | `python scripts/p1_classification.py` | ~3 min | `python scripts/plot_p1.py davis 6yr rf` → `results/figures/p1_confusion_*.png` |
| P2 regression, same-city + zero-shot | `python scripts/p2_regression.py` | ~3 min | `python scripts/plot_p2.py same:davis:6yr gbm` → `results/figures/p2_*.png` |
| P2 regression, K=12 sequence | `python scripts/p2_sequence.py` | ~6 min | `python scripts/plot_p2.py seq:same:davis:6yr lstm` |
| P3 dimension reduction | `python scripts/p3_dimred.py` | ~10 min | `python scripts/plot_p3.py davis` → `p3_variance`, `p3_recon_vs_d`, `p3_score_vs_d`, `p3_embed` |
| P4 semi-supervised | `python scripts/p4_ssl.py` | ~11 min | `python scripts/plot_p4.py` → `p4_label_efficiency.png`, `results/p4_gains.csv` |
| P5 transfer Davis → Amherst | `python scripts/p5_transfer.py` | ~1 min | `python scripts/plot_p5.py` → `p5_transfer.png`, `results/p5_gains.csv` |

`summarize.py` prints mean ± std tables from `results.csv`. By default it uses
the latest commit of that problem.
```bash
python scripts/summarize.py P2 --metric nrmse
python scripts/summarize.py P1 --metric balanced_acc
```

## Reproducibility
- Seeds are 0, 1 and 2 (`pv.seeds`). The code sets them for numpy, Python and
  torch before every model fit.
- Each city has one fixed test window: the last 20% of its 3-yr sheet
  (2016-05-26 14:00 to 2016-12-31, Amherst 2020). Training uses every earlier row
  of the 3-yr or 6-yr sheet, so both histories are scored on the same test rows.
- `results/splits.csv` holds the exact row indices. They are 0-based data rows
  (Excel row = row + 2).
- The imputer, scaler, one-hot encoder and power-tercile cut-points fit on
  training rows only (sklearn `Pipeline`).
- The split is fixed, so the seeds change only the model randomness.
  Deterministic models (e.g. ridge) show std 0.

## Rules the code enforces
- The split is chronological. An assert checks that every train timestamp comes
  before every test timestamp.
- An outage is a row with power < 1% of the train max while GHI > 200 W/m² and
  surface albedo < 0.5 (no snow). The code drops outages from train only. Snow
  rows stay. The code drops NaN targets from test.
- Sky-label features cannot include GHI, Clearsky GHI, the clear-sky index, DHI,
  DNI or power, because DHI + DNI·cos(zenith) rebuilds GHI. `check_data.py`
  checks this.
- Cloud Type is one-hot encoded. Type 1 is merged into type 0, because its coding
  shifts in 2016.
- No sequence window spans a gap. The step from 15:00 to 10:00 the next day
  counts as a normal step.

## Layout
| Path | What it does |
| --- | --- |
| `configs/features.py` | Feature lists per problem and the banned columns |
| `src/pv/data.py` | Load sheets, canonical column names, timestamps, time features, clear-sky index, outage rule |
| `src/pv/splits.py` | The fixed test window per city; 3-yr or 6-yr history |
| `src/pv/labels.py` | Sky label (k cuts 0.4 / 0.85) and power terciles (fit on train) |
| `src/pv/preprocess.py` | Impute + scale + one-hot, fit inside a Pipeline on train only |
| `src/pv/sequences.py` | Gap-aware K=12 windows |
| `src/pv/nets.py` | PyTorch MLP (regressor, classifier, warm start), autoencoder, LSTM, sklearn-style |
| `src/pv/reduce.py` | PCA, subsampled kernel PCA, autoencoder reducers; explained variance, reconstruction MSE |
| `src/pv/ssl.py` | Label masking and the AE-pretrained MLP for P4 |
| `src/pv/metrics.py` | RMSE / nRMSE / MAE, balanced accuracy, macro F1, per-class metrics |
| `src/pv/results.py` | Append-only `results/results.csv` |
| `src/pv/seeds.py` | Seeds 0, 1, 2 |
| `scripts/p*_*.py` | One runner per problem (table above) |
| `scripts/plot_p*.py`, `summarize.py` | Figures and mean ± std tables from `results.csv` |
| `tests/` | Pipeline-rule tests on a synthetic workbook |
| `results/` | `results.csv`, `splits.csv`, gain tables, run logs, `figures/` |
