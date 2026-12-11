"""Chronological model comparison and final full-history Rossmann refit."""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from src.evaluate import evaluate_predictions
from src.feature_engineering import (
    CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    build_features,
    build_training_features,
)
from src.predict import generate_test_predictions

TRAIN_END = pd.Timestamp("2015-06-13")
VALIDATION_START = pd.Timestamp("2015-06-14")
VALIDATION_END = pd.Timestamp("2015-07-31")


def chronological_split(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """Return train / test-store validation frames at the fixed A3 dates."""
    train = train_df.copy()
    train["Date"] = pd.to_datetime(train["Date"], errors="raise").dt.normalize()
    official_test_stores = set(pd.to_numeric(test_df["Store"], errors="raise").unique())
    development = train.loc[train["Date"].le(TRAIN_END)].copy()
    validation = train.loc[
        train["Date"].between(VALIDATION_START, VALIDATION_END)
        & pd.to_numeric(train["Store"], errors="raise").isin(official_test_stores)
    ].copy()
    if development.empty or validation.empty:
        raise ValueError("Training or validation interval is empty")
    if development["Date"].max() != TRAIN_END:
        raise ValueError("Development data does not reach 2015-06-13")
    if validation["Date"].min() != VALIDATION_START or validation["Date"].max() != VALIDATION_END:
        raise ValueError("Validation data does not cover 2015-06-14 through 2015-07-31")
    if (development["Date"] > validation["Date"].min()).any():
        raise AssertionError("Chronological split overlaps")
    return development, validation


def _one_hot(dense=False):
    return OneHotEncoder(
        handle_unknown="ignore", sparse_output=not dense, dtype=np.float32
    )


def _make_pipeline(name: str) -> Pipeline:
    """Build one of three bounded regression candidates."""
    if name in {"Ridge", "RandomForest"}:
        preprocessor = ColumnTransformer(
            transformers=[
                ("categorical", _one_hot(), CATEGORICAL_FEATURES),
                ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), NUMERIC_FEATURES),
            ],
            remainder="drop",
            sparse_threshold=1.0,
            verbose_feature_names_out=False,
        )
        estimator = (
            Ridge(alpha=10.0, solver="lsqr")
            if name == "Ridge"
            else RandomForestRegressor(
                n_estimators=8,
                max_depth=16,
                min_samples_leaf=30,
                max_features=0.8,
                max_samples=0.25,
                n_jobs=-1,
                random_state=42,
            )
        )
        return Pipeline([("preprocess", preprocessor), ("model", estimator)])

    if name == "HistGradientBoosting":
        # Store is omitted here rather than treated as an ordinal number; its
        # 49-day seasonal features carry recent store-level signal. Remaining
        # low-cardinality categorical columns are one-hot encoded densely.
        low_cardinality = [c for c in CATEGORICAL_FEATURES if c != "Store"]
        preprocessor = ColumnTransformer(
            transformers=[
                ("categorical", _one_hot(dense=True), low_cardinality),
                ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), NUMERIC_FEATURES),
            ],
            remainder="drop",
            sparse_threshold=0.0,
            verbose_feature_names_out=False,
        )
        estimator = HistGradientBoostingRegressor(
            max_iter=60,
            learning_rate=0.08,
            max_leaf_nodes=31,
            min_samples_leaf=40,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=42,
        )
        return Pipeline([
            ("preprocess", preprocessor),
            ("float32", FunctionTransformer(
                np.asarray, kw_args={"dtype": np.float32}, feature_names_out="one-to-one"
            )),
            ("model", estimator),
        ])
    raise ValueError(f"Unknown model candidate: {name}")


def _predict_with_closure(pipeline, features, original_rows):
    prediction = np.maximum(
        np.asarray(pipeline.predict(features.loc[:, MODEL_FEATURES]), dtype="float64"), 0.0
    )
    if "Open" in original_rows:
        closed = pd.to_numeric(original_rows["Open"], errors="coerce").eq(0).to_numpy()
        prediction[closed] = 0.0
    return prediction


def _seasonal_naive(history, feature_rows, original_rows):
    """Sales at exact t-49, with a training-history same-weekday fallback."""
    predictions = feature_rows["Sales_Lag_49"].to_numpy(dtype="float64", copy=True)
    missing = ~np.isfinite(predictions)
    if missing.any():
        fallback_history = history.loc[
            pd.to_numeric(history["Sales"], errors="coerce").gt(0)
        ].copy()
        fallback_history["_Weekday"] = pd.to_datetime(fallback_history["Date"]).dt.dayofweek
        store_weekday = fallback_history.groupby(["Store", "_Weekday"])["Sales"].median()
        weekday = fallback_history.groupby("_Weekday")["Sales"].median()
        global_median = float(fallback_history["Sales"].median()) if len(fallback_history) else 0.0
        for position in np.flatnonzero(missing):
            store = original_rows.iloc[position]["Store"]
            day = pd.Timestamp(original_rows.iloc[position]["Date"]).dayofweek
            predictions[position] = store_weekday.get((store, day), weekday.get(day, global_median))
    predictions = np.maximum(predictions, 0.0)
    if "Open" in original_rows:
        predictions[pd.to_numeric(original_rows["Open"], errors="coerce").eq(0).to_numpy()] = 0.0
    return predictions


def _validation_error_analysis(predictions: pd.DataFrame, metrics_dir: Path) -> pd.DataFrame:
    errors = predictions.copy()
    errors["AbsoluteError"] = (errors["ActualSales"] - errors["PredictedSales"]).abs()
    errors["ActualBand"] = pd.qcut(
        errors["ActualSales"].rank(method="first"), 4,
        labels=["Q1 low", "Q2", "Q3", "Q4 high"],
    )
    errors["PromoGroup"] = np.where(
        pd.to_numeric(errors["Promo"], errors="coerce").fillna(0).eq(1), "Promo", "No promo"
    )
    rows = []
    for band, group in errors.groupby("ActualBand", observed=True):
        rows.append({"GroupType": "ActualSalesQuartile", "Group": str(band),
                     **evaluate_predictions(group["ActualSales"], group["PredictedSales"])})
    for group_name, group in errors.groupby("PromoGroup"):
        rows.append({"GroupType": "Promotion", "Group": group_name,
                     **evaluate_predictions(group["ActualSales"], group["PredictedSales"])})
    for store, group in errors.groupby("Store"):
        rows.append({"GroupType": "Store", "Group": str(store),
                     **evaluate_predictions(group["ActualSales"], group["PredictedSales"])})
    result = pd.DataFrame(rows)
    result.to_csv(metrics_dir / "validation_error_analysis.csv", index=False)
    return result


def _save_figures(validation_predictions, importance, figures_dir: Path):
    figures_dir.mkdir(parents=True, exist_ok=True)
    sample = validation_predictions.sample(
        n=min(5000, len(validation_predictions)), random_state=42
    )
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(sample["ActualSales"], sample["PredictedSales"], s=8, alpha=0.3)
    limit = max(sample["ActualSales"].max(), sample["PredictedSales"].max())
    ax.plot([0, limit], [0, limit], color="black", linewidth=1, linestyle="--")
    ax.set(xlabel="Actual sales", ylabel="Predicted sales",
           title="Validation actual vs predicted (5,000-row sample)")
    fig.tight_layout()
    fig.savefig(figures_dir / "ml_validation_actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    top = importance.head(15).sort_values("Importance")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["Feature"], top["Importance"])
    ax.set(xlabel="Increase in validation RMSE when shuffled",
           title="Permutation importance (validation sample)")
    fig.tight_layout()
    fig.savefig(figures_dir / "ml_feature_importance.png", dpi=150)
    plt.close(fig)


def train_models(
    processed_dir: str | Path,
    raw_dir: str | Path,
    models_dir: str | Path,
    metrics_dir: str | Path,
) -> dict:
    """Compare models on fixed chronological validation and refit the winner.

    Training uses positive-sales Open=1 rows only. Full-population validation
    includes all known closed and open-zero rows, with known closed predictions
    set to zero. Preprocessing is fitted separately on development rows for
    validation and on all eligible historical rows for final inference.

    Returns a dictionary with ``model_comparison`` (DataFrame),
    ``selected_model`` (name), ``training_records``, ``validation_records``,
    ``validation_predictions`` (DataFrame), ``test_submission`` (DataFrame),
    and paths to the saved model and metrics.
    """
    processed_dir, raw_dir = Path(processed_dir), Path(raw_dir)
    models_dir, metrics_dir = Path(models_dir), Path(metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(processed_dir / "train_merged.csv", parse_dates=["Date"],
                        dtype={"StateHoliday": "string"}, low_memory=False)
    test = pd.read_csv(processed_dir / "test_merged.csv", parse_dates=["Date"],
                       dtype={"StateHoliday": "string"}, low_memory=False)
    stores = pd.read_csv(raw_dir / "store.csv")
    training_history, validation = chronological_split(train, test)
    test_store_count = pd.to_numeric(test["Store"], errors="raise").nunique()
    if not validation["Store"].nunique() == test_store_count:
        raise ValueError("Primary validation does not cover the official test-store population")
    if validation["Date"].nunique() != 48:
        raise ValueError("Primary validation must cover exactly 48 days")

    train_features = build_training_features(training_history, stores)
    train_labels = pd.to_numeric(training_history["Sales"], errors="raise").to_numpy()
    train_open = pd.to_numeric(training_history["Open"], errors="coerce").eq(1).to_numpy()
    eligible = train_open & (train_labels > 0)
    X_train = train_features.loc[eligible, MODEL_FEATURES]
    y_train = train_labels[eligible]
    if len(y_train) == 0:
        raise ValueError("No positive open-store training rows are available")

    origin = TRAIN_END
    validation_features = build_features(training_history, validation, stores, origin)
    y_validation = pd.to_numeric(validation["Sales"], errors="raise").to_numpy(dtype="float64")
    validation_ids = validation_features[[c for c in ["Store", "Date", "Open"] if c in validation_features]].copy()
    if len(validation_features) != len(validation):
        raise RuntimeError("Feature construction changed validation row coverage")
    baseline = _seasonal_naive(training_history, validation_features, validation)
    result_rows = []
    prediction_columns = {
        "Store": validation["Store"].to_numpy(),
        "Date": pd.to_datetime(validation["Date"]).to_numpy(),
        "Open": validation["Open"].to_numpy(),
        "Promo": validation["Promo"].to_numpy(),
        "ActualSales": y_validation,
        "SeasonalNaive": baseline,
    }
    baseline_metrics = evaluate_predictions(y_validation, baseline)
    result_rows.append({"Model": "SeasonalNaive", "Configuration":
                        "Sales(t-49); fallback=store/weekday median, weekday median, global median",
                        "FitSeconds": 0.0, **baseline_metrics, "RMSPEImprovementPct": 0.0})

    candidates = ["Ridge", "RandomForest", "HistGradientBoosting"]
    pipelines = {}
    validation_predictions = {}
    configurations = {
        "Ridge": "Ridge(alpha=10), sparse one-hot categories + median-imputed numeric features",
        "RandomForest": "8 trees, max_depth=16, min_samples_leaf=30, max_features=0.8, max_samples=0.25, n_jobs=-1",
        "HistGradientBoosting": "60 iterations, 31 leaves, learning_rate=0.08, min_samples_leaf=40; no ordinal Store feature",
    }
    for name in candidates:
        print(f"Fitting {name} on {len(y_train):,} eligible development rows...", flush=True)
        pipeline = _make_pipeline(name)
        start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start
        prediction = _predict_with_closure(pipeline, validation_features, validation)
        metric = evaluate_predictions(y_validation, prediction)
        improvement = (baseline_metrics["RMSPE"] - metric["RMSPE"]) / baseline_metrics["RMSPE"] * 100
        result_rows.append({"Model": name, "Configuration": configurations[name],
                            "FitSeconds": round(fit_seconds, 2), **metric,
                            "RMSPEImprovementPct": improvement})
        validation_predictions[name] = prediction
        pipelines[name] = pipeline
        print(f"  fit={fit_seconds:.1f}s MAE={metric['MAE']:.2f} RMSE={metric['RMSE']:.2f} RMSPE={metric['RMSPE']:.2f}%", flush=True)

    comparison = pd.DataFrame(result_rows)
    candidates_metrics = comparison.loc[comparison["Model"].ne("SeasonalNaive")]
    best_rmspe = float(candidates_metrics["RMSPE"].min())
    # Avoid a large runtime penalty for a negligible validation difference:
    # retain candidates within 5% relative RMSPE of the best, then choose the
    # fastest measured fit (RMSE breaks a runtime tie).
    practical_candidates = candidates_metrics.loc[
        candidates_metrics["RMSPE"].le(best_rmspe * 1.05)
    ]
    selected_name = str(
        practical_candidates.sort_values(["FitSeconds", "RMSE"]).iloc[0]["Model"]
    )
    comparison["SelectionRule"] = (
        "fastest candidate within 5% relative validation RMSPE of best; RMSE tie-break"
    )
    selected_prediction = validation_predictions[selected_name]
    comparison["Selected"] = comparison["Model"].eq(selected_name)
    comparison.to_csv(metrics_dir / "model_comparison.csv", index=False)

    prediction_table = pd.DataFrame(prediction_columns)
    for name, values in validation_predictions.items():
        prediction_table[f"Predicted_{name}"] = values
    prediction_table["PredictedSales"] = selected_prediction
    prediction_table.to_csv(metrics_dir / "validation_predictions.csv", index=False)

    selected_pipeline = pipelines[selected_name]
    # Release fitted non-selected candidates before interpretation and refitting.
    pipelines = {selected_name: selected_pipeline}
    importance_input = validation_features.loc[:, MODEL_FEATURES].sample(
        n=min(1000, len(validation_features)), random_state=42
    )
    importance_target = validation.reset_index(drop=True).loc[
        importance_input.index, "Sales"
    ].astype(float).to_numpy()
    # Permute only a bounded validation sample and use RMSE increase for an
    # understandable, model-agnostic interpretation result.
    importance = permutation_importance(
        selected_pipeline, importance_input, importance_target,
        scoring="neg_root_mean_squared_error", n_repeats=2,
        random_state=42, n_jobs=1,
    )
    importance_table = pd.DataFrame({
        "Feature": MODEL_FEATURES,
        "Importance": importance.importances_mean,
        "Std": importance.importances_std,
    }).sort_values("Importance", ascending=False)
    importance_table.to_csv(metrics_dir / "feature_importance.csv", index=False)
    error_frame = prediction_table[["Store", "Date", "Open", "Promo", "ActualSales"]].copy()
    error_frame["PredictedSales"] = selected_prediction
    _validation_error_analysis(error_frame, metrics_dir)
    _save_figures(prediction_table, importance_table, metrics_dir.parent / "figures")

    # Refit winner and all learned preprocessing on eligible full history only.
    full_features = build_training_features(train, stores)
    full_sales = pd.to_numeric(train["Sales"], errors="raise").to_numpy()
    full_open = pd.to_numeric(train["Open"], errors="coerce").eq(1).to_numpy()
    full_eligible = full_open & (full_sales > 0)
    final_pipeline = _make_pipeline(selected_name)
    print(f"Refitting selected {selected_name} on {int(full_eligible.sum()):,} full-history rows...", flush=True)
    final_fit_start = time.perf_counter()
    final_pipeline.fit(full_features.loc[full_eligible, MODEL_FEATURES], full_sales[full_eligible])
    final_fit_seconds = round(time.perf_counter() - final_fit_start, 2)
    print(f"  full-history refit={final_fit_seconds:.2f}s", flush=True)
    comparison["FullHistoryRefitSeconds"] = np.nan
    comparison.loc[comparison["Model"].eq(selected_name), "FullHistoryRefitSeconds"] = final_fit_seconds
    comparison.to_csv(metrics_dir / "model_comparison.csv", index=False)
    bundle = {
        "pipeline": final_pipeline,
        "selected_model": selected_name,
        "feature_columns": MODEL_FEATURES,
        "forecast_horizon_days": 48,
        "lag_days": 49,
        "validation_origin": str(TRAIN_END.date()),
        "full_history_through": str(pd.to_datetime(train["Date"]).max().date()),
        "training_policy": "Open=1 and Sales>0; open zero-sales retained only in validation; known Open=0 predicts zero",
        "configuration": configurations[selected_name],
        "selection_rule": "fastest candidate within 5% relative validation RMSPE of best; RMSE tie-break",
        "full_history_refit_seconds": final_fit_seconds,
        "prediction_policy": "clip to finite non-negative; Open=0 => 0",
    }
    artifact_path = models_dir / "selected_model.joblib"
    joblib.dump(bundle, artifact_path, compress=3)
    with (models_dir / "training_metadata.json").open("w", encoding="utf-8") as fp:
        json.dump({k: v for k, v in bundle.items() if k != "pipeline"}, fp, indent=2)

    submission = generate_test_predictions(
        processed_dir, raw_dir, models_dir, metrics_dir
    )
    # Useful measured coverage metadata (no test-set ground-truth metrics).
    coverage = {
        "test_rows": int(len(test)),
        "predictions": int(len(submission)),
        "unique_test_ids": int(test["Id"].nunique()),
        "submission_rows": int(len(submission)),
        "missing_predictions": int(submission["Sales"].isna().sum()),
        "closed_test_rows": int(pd.to_numeric(test["Open"], errors="coerce").eq(0).sum()),
    }
    with (metrics_dir / "prediction_coverage.json").open("w", encoding="utf-8") as fp:
        json.dump(coverage, fp, indent=2)
    print(f"Selected {selected_name}; artifacts saved to {artifact_path}", flush=True)
    return {
        "model_comparison": comparison,
        "selected_model": selected_name,
        "training_records": int(len(y_train)),
        "validation_records": int(len(validation)),
        "validation_predictions": prediction_table,
        "test_submission": submission,
        "model_path": artifact_path,
        "metrics_dir": metrics_dir,
        "prediction_coverage": coverage,
    }
