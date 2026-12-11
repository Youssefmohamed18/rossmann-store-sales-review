"""Reusable 48-day, fixed-origin sales prediction functions."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.feature_engineering import MODEL_FEATURES, build_features


def _load_bundle(model_dir: str | Path) -> dict:
    path = Path(model_dir)
    if path.is_dir():
        path = path / "selected_model.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Saved inference model not found: {path}")
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        raise ValueError(f"Unsupported model artifact: {path}")
    return bundle


def _fallback_sales(history_df: pd.DataFrame, store, date) -> float:
    """Same-weekday store median; then weekday and global history medians."""
    hist = history_df.copy()
    hist["Date"] = pd.to_datetime(hist["Date"], errors="raise")
    hist["Sales"] = pd.to_numeric(hist["Sales"], errors="coerce")
    hist = hist.loc[hist["Sales"].gt(0)]
    weekday = pd.Timestamp(date).dayofweek
    same_store_day = hist.loc[
        hist["Store"].eq(store) & hist["Date"].dt.dayofweek.eq(weekday), "Sales"
    ]
    if len(same_store_day):
        return float(same_store_day.median())
    same_weekday = hist.loc[hist["Date"].dt.dayofweek.eq(weekday), "Sales"]
    if len(same_weekday):
        return float(same_weekday.median())
    return float(hist["Sales"].median()) if len(hist) else 0.0


def predict_sales(
    model_dir: str | Path,
    history_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    store_df: pd.DataFrame,
    forecast_origin,
) -> pd.DataFrame:
    """Predict store-day Sales using a saved model and origin-available data.

    Args:
        model_dir: ``models/`` or the saved ``selected_model.joblib`` path.
        history_df: Historical Store/Date/Sales rows available at origin.
            Customers may be present but are ignored.
        forecast_df: Known future store-day rows, including Open for the known
            closed-store zero rule, plus calendar/promotion fields and optional Id.
        store_df: One row per Store of store metadata.
        forecast_origin: Latest permitted historical date. The forecast must
            fall within the next 48 calendar days.

    Returns:
        DataFrame with Store, Date, PredictedSales and Id when supplied.
        Predictions are finite and non-negative; known Open=0 rows are zero.
    """
    if "Open" not in forecast_df:
        raise ValueError("forecast_df must include Open to apply the closed-store rule")
    features = build_features(history_df, forecast_df, store_df, forecast_origin)
    bundle = _load_bundle(model_dir)
    feature_columns = bundle.get("feature_columns", MODEL_FEATURES)
    missing = sorted(set(feature_columns) - set(features.columns))
    if missing:
        raise ValueError(f"Prediction features are missing required columns: {missing}")
    prediction = np.asarray(
        bundle["pipeline"].predict(features.loc[:, feature_columns]), dtype="float64"
    )
    if len(prediction) != len(features):
        raise RuntimeError("Model returned a different number of predictions than inputs")
    prediction = np.maximum(prediction, 0.0)
    is_closed = pd.to_numeric(forecast_df["Open"], errors="coerce").eq(0).to_numpy()
    prediction[is_closed] = 0.0

    result = features[[c for c in ["Store", "Date", "Id"] if c in features]].copy()
    result["PredictedSales"] = prediction
    result["Store"] = pd.to_numeric(result["Store"], errors="coerce").astype("Int64")
    result["Date"] = pd.to_datetime(result["Date"])
    if not np.isfinite(result["PredictedSales"]).all():
        raise RuntimeError("Prediction produced non-finite values")
    return result


def generate_test_predictions(
    processed_dir: str | Path,
    raw_dir: str | Path,
    models_dir: str | Path,
    output_dir: str | Path,
) -> pd.DataFrame:
    """Generate test predictions, test_predictions.csv and official submission.

    The return value is the submission DataFrame with exactly ``Id, Sales`` in
    sample-submission order. No test-set performance metrics are calculated.
    """
    processed_dir, raw_dir, output_dir = map(Path, (processed_dir, raw_dir, output_dir))
    train = pd.read_csv(processed_dir / "train_merged.csv", parse_dates=["Date"],
                        dtype={"StateHoliday": "string"}, low_memory=False)
    test = pd.read_csv(processed_dir / "test_merged.csv", parse_dates=["Date"],
                       dtype={"StateHoliday": "string"}, low_memory=False)
    stores = pd.read_csv(raw_dir / "store.csv")
    sample = pd.read_csv(raw_dir / "sample_submission.csv")
    if sample["Id"].duplicated().any() or test["Id"].duplicated().any():
        raise ValueError("Id must be unique in test and sample_submission")
    if set(sample["Id"]) != set(test["Id"]):
        raise ValueError("sample_submission Id values do not match official test rows")
    origin = train["Date"].max()
    predictions = predict_sales(models_dir, train, test, stores, origin)
    if predictions["Id"].duplicated().any() or len(predictions) != len(test):
        raise RuntimeError("Predictions do not provide exactly one row per test Id")
    if predictions["PredictedSales"].isna().any():
        raise RuntimeError("One or more official test rows have no prediction")
    output_dir.mkdir(parents=True, exist_ok=True)
    test_output = predictions[["Id", "Store", "Date", "PredictedSales"]].copy()
    test_output["Id"] = pd.to_numeric(test_output["Id"], errors="raise").astype("int64")
    test_output.to_csv(output_dir / "test_predictions.csv", index=False)
    submission = sample[["Id"]].merge(
        predictions[["Id", "PredictedSales"]], on="Id", how="left", validate="one_to_one", sort=False
    )
    submission = submission.rename(columns={"PredictedSales": "Sales"})
    if submission["Sales"].isna().any() or len(submission) != len(sample):
        raise RuntimeError("Submission coverage does not match sample_submission")
    submission["Sales"] = submission["Sales"].astype("float64")
    submission.to_csv(output_dir / "submission.csv", index=False)
    return submission
