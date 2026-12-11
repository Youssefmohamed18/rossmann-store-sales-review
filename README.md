# Rossmann Store Sales Forecasting

A retail forecasting project that predicts daily sales for each Rossmann store over a fixed 48-day horizon. It covers data auditing, cleaning, exploratory analysis, time-aware feature engineering, model comparison, and an interactive Dash dashboard.

**Historical validation:** HistGradientBoosting achieved **18.65% RMSPE**, **0.907 R²**, and **60.79% lower RMSPE** than the seasonal baseline. The final model produced **41,088 forecasts for 856 stores** covering **1 August to 17 September 2015**.

![Rossmann Store Sales project infographic](infograph.webp)

## Quick start

Use **Python 3.14**. The review environment uses Python 3.14.4. Run these commands from the project root after cloning or downloading the repository.

### 1. Install dependencies

Windows PowerShell:

~~~powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

macOS or Linux:

~~~bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
~~~

### 2. Download the raw data

From the [Rossmann Store Sales competition data page on Kaggle](https://www.kaggle.com/competitions/rossmann-store-sales/data), download and extract the four CSVs. Create `data/raw/` in the repository root, then place the files directly inside it:

~~~text
data/raw/
├── train.csv
├── test.csv
├── store.csv
└── sample_submission.csv
~~~

The repository contains code, documentation, and EDA figures. The dataset, fitted model, and generated CSV outputs are built locally using the steps below.

### 3. Build the data, train the model, and open Dash

~~~powershell
.\.venv\Scripts\python.exe code/02_data_cleaning.py
.\.venv\Scripts\python.exe code/05_machine_learning.py
.\.venv\Scripts\python.exe app.py
~~~

On macOS and Linux, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python` in these commands. Wait for each command to finish before starting the next. Leave the Dash command running and open [http://127.0.0.1:8050/](http://127.0.0.1:8050/). The first run trains three regression models and can take several minutes, depending on the machine.

You can run the dashboard after phase 2 to explore historical data. Run phase 5 for **ML Results** and **Forecasting**, then start or restart Dash so it loads the generated files.

## Project workflow

| Phase | Script | What it does |
| --- | --- | --- |
| 1. Data understanding | [01_data_understanding.py](code/01_data_understanding.py) | Audits tables, store-day keys, missing values, date coverage, and submission IDs. |
| 2. Data cleaning | [02_data_cleaning.py](code/02_data_cleaning.py) | Reviews gaps and known closures, cleans store metadata, and joins it to the daily rows. Writes `data/processed/`. |
| 3. Exploratory analysis | [03_exploratory_data_analysis.py](code/03_exploratory_data_analysis.py) | Produces [EDA figures](reports/figures) from the cleaned files. See [weekday sales](reports/figures/Mean-sales-by-weekday.png), [monthly sales](reports/figures/Monthly-mean-sales-on-open-days.png), and [promotion sales](reports/figures/open-day-sales-by-promo.png). |
| 4. Initial preprocessing | [04_preprocessing_and_feature_engineering.py](code/04_preprocessing_and_feature_engineering.py) | Builds optional sparse matrices under `artifacts/model_ready/` for the initial preprocessing experiment. |
| 5. Forecasting pipeline | [05_machine_learning.py](code/05_machine_learning.py) | Builds the final feature set from the cleaned data, compares models, refits the selected pipeline, and writes forecasts under `artifacts/ml/`. |
| Dashboard | [app.py](app.py) | Displays historical analysis, validation results, and per-store forecasts with Dash and Plotly. |

For a full project walkthrough, run phases **1 → 2 → 3 → 4 → 5** and then start Dash. Phase 4 is an independent experiment. The final training pipeline reads the cleaned CSVs from phase 2 and fits its own preprocessing. To regenerate forecasts using a fitted model, run phase 5 with `--predict-only`. Pass `--output-dir` in both training and prediction-only mode when working outside the default output folder.

## Dataset and feature decisions

- Each record represents one store and one date. `train.csv` contains 1,017,209 historical rows across 1,115 stores. `test.csv` contains 41,088 rows across 856 stores. Forecasts are store-level daily totals for retail planning.
- Store-days absent from the source stay absent. Recorded closures receive a zero prediction, and open days with recorded zero sales are kept as a distinct case. Regression training uses known open days with positive sales.
- EDA compares open-day sales across time, promotions, and store groups. Higher average sales on recorded promotion days are a descriptive association.
- The final features include calendar, store, promotion, holiday, competition, and historical sales inputs. The prediction-date lag uses the same store's sales 49 calendar days earlier, and the rolling feature summarizes the seven days ending there. Both are available at the forecast cut-off for the entire 48-day window.
- `Customers` is useful for historical analysis and is excluded from the model because future customer counts are unavailable. Encoders and imputers are fitted on the development data during evaluation.

## Validation and model selection

Development runs through **13 June 2015**. Chronological validation covers **14 June–31 July 2015** and uses the same 856 stores as the official test window. RMSPE is calculated only for rows with positive actual sales, 35,262 of the 41,088 validation rows. The official test dataset contains forecast inputs without actual sales.

| Method | Validation RMSPE | Validation MAE | Validation R² |
| --- | ---: | ---: | ---: |
| Seasonal Naive | 47.57% | 2,165.76 | 0.239 |
| Ridge | 35.83% | 1,587.02 | 0.662 |
| Random Forest | **18.23%** | 777.24 | 0.904 |
| HistGradientBoosting (selected) | **18.65%** | **770.74** | **0.907** |

The selection rule favors the fastest trained candidate within 5% relative RMSPE of the best score. Random Forest had the lowest RMSPE. HistGradientBoosting was within that margin and fit in 4.38 seconds versus 34.81 seconds for Random Forest in the reference run. Fit time depends on hardware. The selected model refits through 31 July 2015 and forecasts every official test ID, with zero expected sales for 5,984 known closed store-days.

## Dashboard and generated outputs

- **Overview** shows historical KPIs, weekly and monthly patterns, and a store-type comparison.
- **Promos & Holidays** compares sales across promotional and calendar groups.
- **Lags & ML Prep** shows time-based signals and how they feed the forecasting pipeline.
- **ML Results** shows the fixed validation comparison, actual versus predicted sales, and feature importance.
- **Forecasting** lets you select a store and view its 48 forecasts in a chart and a table. Dash reads the saved forecast file. Historical filters apply to the EDA views.

| Generated file | Location |
| --- | --- |
| Cleaned and joined daily data | `data/processed/train_merged.csv` and `test_merged.csv` |
| Fitted pipeline and training metadata | `artifacts/ml/models/` |
| Model comparison, validation predictions, error breakdown, and feature importance | `artifacts/ml/reports/metrics/` |
| Per-store predictions with dates | `artifacts/ml/reports/metrics/test_predictions.csv` |
| Competition-format output and coverage checks | `artifacts/ml/reports/metrics/submission.csv` and `prediction_coverage.json` |

Shared implementation is under [src/](src/), with styling and browser-side KPI behavior under [assets/](assets/). For WSGI hosting, the entry point is `app:server`. Configure packaged data and artifacts through `ROSSMANN_DATA_DIR`, `ROSSMANN_PROCESSED_DIR`, and `ROSSMANN_ML_ARTIFACTS_DIR` when their locations differ from the defaults. `HOST` and `PORT` override the defaults for local execution.

## Team

Salma Abdelhamed Ahmed · Basmala Walid Abdelnaby · Malak Tamer Ahmed · Youssef Mohamed Ramadan
