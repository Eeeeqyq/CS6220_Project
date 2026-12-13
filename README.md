# Flight Arrival Delay Prediction

**CS 6220 – Data Mining Techniques, Northeastern University**

## Overview

We predict whether a flight departing one of four major Northeast airports — Boston Logan (BOS), Newark (EWR), New York JFK (JFK), and Philadelphia (PHL) — will arrive 15 or more minutes late (`ArrDel15`), using only information available before departure. If the data for all four airports proves too large to handle, we may narrow the scope to BOS only.

The data comes from the Bureau of Transportation Statistics (BTS) *Reporting Carrier On-Time Performance (1987–present)* dataset, covering January 2024 through August 2026 (32 months).

**Team:** Tianyou (Eric) Lyu and Marco Lopez

## Project Plan

**Data split (by time).** Flights on the same day share weather and congestion, so we split by date instead of at random:

| Split | Period | Months | Use |
|---|---|---|---|
| Train | Jan 2024 – Jun 2025 | 18 | Model fitting |
| Validation | Jul 2025 – Dec 2025 | 6 | Hyperparameter tuning, model selection, threshold choice |
| Test | Jan 2026 – Aug 2026 | 8 | Final evaluation, used once |

After model selection, we may retrain the best model on train + validation before the final test evaluation.

**Inputs.** Only fields known before departure: airline, origin, destination, distance, scheduled departure and arrival hour, day of week, and month, plus derived features such as holiday proximity and the number of flights scheduled at the origin airport in the same hour. Fields recorded after departure (`DepTime`, `DepDelay`, `ArrTime`, `ArrDelay`, and the delay-cause fields) are used only to build the label or for error analysis. Cancelled and diverted flights are excluded from the main task.

**Models.** Majority-class baseline, historical-rate baseline (late rate by route, or by airline and departure hour), logistic regression, decision tree, random forest, XGBoost, and a multilayer perceptron. KNN is optional, run on a sample.

**Metrics** (for the "late" class): precision, recall, F1, ROC AUC, PR AUC, and the confusion matrix. We use class weights where supported and pick each model's decision threshold on the validation set to maximize F1.

## Repository Structure

```
.
├── data/                 # Not committed
│   ├── raw/              # 32 monthly BTS CSVs (data/raw/YYYY_MM.csv), Jan 2024 – Aug 2026
│   └── processed/        # train_data.csv, val_data.csv, test_data.csv, written by data_preprocessing.ipynb
├── notebooks/
│   ├── data_preprocessing.ipynb              # Reads data/raw/*.csv, writes the three split CSVs to data/processed/
│   ├── model_training_and_evaluation.ipynb   # Reads the split CSVs from data/processed/, trains and evaluates models
│   └── Untitled-1.ipynb                      # Early exploration of January 2024 (reads data/raw/2024_01.csv)
├── project_proposal.pdf
├── src/                  # Data preparation and modeling code
├── reports/              # Write-ups, figures, and presentations
├── sample_2024_01.csv    # 5,000-row sample of January 2024, four study airports (committed)
└── requirements.txt
```

## Getting the Data

We need 32 monthly files, January 2024 through August 2026.

### Option A: Shared drive (recommended)

The full raw data (zipped monthly files named `YYYY_MM.zip`) is on our shared drive: [Link to raw data](https://northeastern-my.sharepoint.com/:f:/g/personal/lyu_ti_northeastern_edu/IgCBZZTn6eo4TqIP_oqu8RwyAYgKaWikWlUmTdN5MahDyAw?e=3YgHeK)

Put the monthly CSVs in `data/raw/` so you end up with `data/raw/YYYY_MM.csv` (e.g., `data/raw/2024_01.csv`).

### Option B: Download from BTS

1. Go to <https://www.transtats.bts.gov/Tables.asp?QO_VQ=EFD> and click **Download** next to *Reporting Carrier On-Time Performance (1987–present)*.
2. Set the filters:
   - **Filter Geography:** All
   - **Filter Year:** the year you want
   - **Filter Period:** one month (each download covers one month)
3. Leave **Prezipped File** unchecked.
4. Uncheck the 6 airport/city-market ID fields that are ticked by default (`OriginAirportID`, `OriginAirportSeqID`, `OriginCityMarketID`, and the three `Dest…` equivalents). Make sure `Origin` and `OriginCityName` are ticked instead.
5. Tick exactly these fields:

   | Category | Fields |
   |---|---|
   | Time period | `Year`, `Month`, `DayofMonth`, `DayOfWeek`, `FlightDate` |
   | Airline | `Reporting_Airline`, `Tail_Number`, `Flight_Number_Reporting_Airline` |
   | Origin | `Origin`, `OriginCityName`, `OriginState` |
   | Destination | `Dest`, `DestCityName`, `DestState` |
   | Departure | `CRSDepTime`, `DepTime`, `DepDelay`, `DepTimeBlk` |
   | Arrival | `CRSArrTime`, `ArrTime`, `ArrDelay`, `ArrDel15`, `ArrTimeBlk` |
   | Cancellations / diversions | `Cancelled`, `CancellationCode`, `Diverted` |
   | Flight summary | `CRSElapsedTime`, `Distance` |
   | Delay causes | `CarrierDelay`, `WeatherDelay`, `NASDelay`, `SecurityDelay`, `LateAircraftDelay` |

6. Save each month as `data/raw/YYYY_MM.csv` (e.g., `data/raw/2024_01.csv`).

> **Note:** The downloaded CSV uses uppercase column names (e.g., `FL_DATE` for `FlightDate`, `OP_UNIQUE_CARRIER` for `Reporting_Airline`, `ARR_DEL15` for `ArrDel15`).

> **Note:** Not all of these fields are used as features. Fields such as `DepTime`, `DepDelay`, `ArrTime`, and the delay-cause columns are only known after departure. We keep them for analysis and labeling, but they must not be used as model inputs.

## Setup

We use a virtual environment in `.venv/` at the repo root (already in `.gitignore`). It was created with Python 3.14 (Homebrew `python3.14`), but Python 3.10+ should work. The macOS built-in `/usr/bin/python3` (3.9) is too old.

```bash
python3 -m venv .venv          # or: python3.14 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` installs pandas, numpy, pyarrow, scikit-learn, lightgbm, xgboost, matplotlib, seaborn, jupyter, and ipykernel.

Optionally, register the environment as a Jupyter kernel:

```bash
python -m ipykernel install --user --name cs6220 --display-name "CS6220 (.venv)"
```

> **Note (macOS):** LightGBM and XGBoost need OpenMP. If importing either fails with a `libomp` error, run `brew install libomp`.

Then run the notebooks in `notebooks/`, in order:

1. `data_preprocessing.ipynb` reads every CSV in `data/raw/` and writes `train_data.csv`, `val_data.csv`, and `test_data.csv` to `data/processed/`.
2. `model_training_and_evaluation.ipynb` loads those three files from `data/processed/` and trains and evaluates the models.

> **Note:** No path editing is needed: when the notebooks are run from `notebooks/`, paths resolve automatically, and `data/processed/` is created if missing.

To explore the data without downloading anything, use `sample_2024_01.csv`.

## Note on Data

The raw data is not committed because the monthly files exceed GitHub's file size limits. Only the small `sample_2024_01.csv` is tracked in the repo. `.gitignore` excludes `data/`, `*.csv`, `*.zip`, and `*.parquet`, with an exception for `sample_2024_01.csv`.
