"""Point-in-time-safe feature construction for Rossmann store-day sales.

The public :func:`build_features` supports a single fixed-origin forecast of at
most 48 calendar days. Historical sales features use exact calendar dates;
missing store-days stay missing and are never converted to zero.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

LAG_DAYS = 49
SUPPORTED_HORIZON_DAYS = 48
CATEGORICAL_FEATURES = [
    "Store", "StoreType", "Assortment", "StateHoliday", "PromoInterval"
]
NUMERIC_FEATURES = [
    "DayOfWeek", "Year", "Month", "Day", "WeekOfYear", "DayOfYear",
    "IsWeekend", "IsMonthStart", "IsMonthEnd", "Promo", "Promo2",
    "Promo2Established", "Promo2RenewalMonth", "Promo_x_Promo2Established",
    "SchoolHoliday", "SchoolHoliday_Weekend", "CompetitionDistance",
    "CompetitionAgeMonths", "HasCompetitionDistance", "HasCompetitionInfo",
    "HasPromo2Info", "Sales_Lag_49", "Sales_Roll7_Lag49",
]
MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
_METADATA_COLUMNS = [
    "StoreType", "Assortment", "CompetitionDistance",
    "CompetitionOpenSinceMonth", "CompetitionOpenSinceYear", "Promo2",
    "Promo2SinceWeek", "Promo2SinceYear", "PromoInterval",
    "has_competition_info", "has_promo2_info",
]
_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


def _require_columns(frame: pd.DataFrame, required: Iterable[str], name: str) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _numeric_column(frame: pd.DataFrame, column: str, default=np.nan) -> pd.Series:
    if column in frame:
        return pd.to_numeric(frame[column], errors="coerce")
    return pd.Series(default, index=frame.index, dtype="float64")


def _merge_store_metadata(forecast: pd.DataFrame, store_df: pd.DataFrame) -> pd.DataFrame:
    """Use the supplied store table as the authoritative metadata source."""
    _require_columns(store_df, ["Store"], "store_df")
    if store_df["Store"].isna().any() or store_df["Store"].duplicated().any():
        raise ValueError("store_df must contain exactly one non-missing row per Store")
    data = forecast.copy()
    known_stores = set(store_df["Store"].astype("string"))
    requested_stores = set(data["Store"].astype("string"))
    missing_stores = requested_stores - known_stores
    if missing_stores:
        raise ValueError(f"store_df has no metadata for forecast stores: {sorted(missing_stores)}")
    metadata = [c for c in _METADATA_COLUMNS if c in store_df.columns]
    if metadata:
        lookup_frame = store_df[["Store", *metadata]].copy()
        lookup_frame["_StoreKey"] = lookup_frame["Store"].astype("string")
        lookup = lookup_frame.set_index("_StoreKey")
        store_keys = data["Store"].astype("string")
        for column in metadata:
            data[column] = store_keys.map(lookup[column])
    return data


def _feature_frame(
    history_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    store_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build calendar, metadata, and 49-day history features without targets."""
    _require_columns(history_df, ["Store", "Date", "Sales"], "history_df")
    _require_columns(forecast_df, ["Store", "Date"], "forecast_df")
    if history_df.empty or forecast_df.empty:
        raise ValueError("history_df and forecast_df must not be empty")
    history = history_df[["Store", "Date", "Sales"]].copy()
    history["Date"] = pd.to_datetime(history["Date"], errors="raise").dt.normalize()
    if history["Store"].isna().any() or history["Date"].isna().any():
        raise ValueError("history_df must have non-missing Store and Date keys")
    history["Store"] = history["Store"].astype("string")
    history["Sales"] = pd.to_numeric(history["Sales"], errors="coerce")
    if history.duplicated(["Store", "Date"]).any():
        raise ValueError("history_df must have at most one Sales value per Store/Date")
    forecast = forecast_df.copy().reset_index(drop=True)
    forecast["Date"] = pd.to_datetime(forecast["Date"], errors="raise").dt.normalize()
    if forecast["Store"].isna().any() or forecast["Date"].isna().any():
        raise ValueError("forecast_df must have non-missing Store and Date keys")
    if forecast.duplicated(["Store", "Date"]).any():
        raise ValueError("forecast_df must have at most one row per Store/Date")
    data = _merge_store_metadata(forecast, store_df)
    data["Store"] = data["Store"].astype("string")

    # Store-day keys are explicit; no row-position shifts or missing-day filling.
    history_by_store = {
        store: group.set_index("Date")["Sales"].sort_index()
        for store, group in history.groupby("Store", sort=False)
    }
    lag = np.full(len(data), np.nan, dtype="float64")
    rolling = np.full(len(data), np.nan, dtype="float64")
    for store, row_indices in data.groupby("Store", sort=False).groups.items():
        indices = np.asarray(list(row_indices), dtype="int64")
        dates = pd.DatetimeIndex(data.loc[indices, "Date"])
        source_dates = dates - pd.Timedelta(days=LAG_DAYS)
        series = history_by_store.get(store)
        if series is None:
            continue
        lag[indices] = series.reindex(source_dates).to_numpy(dtype="float64")
        if len(source_dates):
            calendar = pd.date_range(
                source_dates.min() - pd.Timedelta(days=6), source_dates.max(), freq="D"
            )
            observed = series.reindex(calendar)
            rolling_by_date = observed.rolling(window=7, min_periods=1).mean()
            rolling[indices] = rolling_by_date.reindex(source_dates).to_numpy(dtype="float64")
    data["Sales_Lag_49"] = lag
    data["Sales_Roll7_Lag49"] = rolling

    dates = data["Date"]
    data["DayOfWeek"] = dates.dt.dayofweek.add(1).astype("int8")
    data["Year"] = dates.dt.year.astype("int16")
    data["Month"] = dates.dt.month.astype("int8")
    data["Day"] = dates.dt.day.astype("int8")
    data["WeekOfYear"] = dates.dt.isocalendar().week.astype("int16")
    data["DayOfYear"] = dates.dt.dayofyear.astype("int16")
    data["IsWeekend"] = dates.dt.dayofweek.isin([5, 6]).astype("int8")
    data["IsMonthStart"] = dates.dt.is_month_start.astype("int8")
    data["IsMonthEnd"] = dates.dt.is_month_end.astype("int8")

    for column, default in [("Promo", 0), ("Promo2", 0), ("SchoolHoliday", 0)]:
        if column not in data:
            data[column] = default
        data[column] = pd.to_numeric(data[column], errors="coerce").fillna(default)
    if "StateHoliday" not in data:
        data["StateHoliday"] = "0"
    if "PromoInterval" not in data:
        data["PromoInterval"] = "No Promo2"

    # Promo2SinceWeek/Year denotes the program start; PromoInterval denotes
    # recurring renewal/start months, not the only months when an offer is live.
    start_tokens = (
        _numeric_column(data, "Promo2SinceYear", default=0).fillna(0).astype(int).astype(str)
        + "-W"
        + _numeric_column(data, "Promo2SinceWeek", default=0).fillna(0).astype(int).astype(str).str.zfill(2)
        + "-1"
    )
    start_date = pd.to_datetime(start_tokens, format="%G-W%V-%u", errors="coerce")
    started = data["Promo2"].eq(1) & start_date.notna() & dates.ge(start_date)
    data["Promo2Established"] = started.astype("int8")
    intervals = data["PromoInterval"].fillna("").astype(str).str.lower()
    data["Promo2RenewalMonth"] = [
        int(bool(match) and month in [_MONTHS.get(token.strip()[:3]) for token in interval.split(",")])
        for month, interval in zip(dates.dt.month, intervals)
        for match in [True]
    ]
    data["Promo_x_Promo2Established"] = (
        data["Promo"].eq(1) & data["Promo2Established"].eq(1)
    ).astype("int8")
    data["SchoolHoliday_Weekend"] = (
        data["SchoolHoliday"].eq(1) & data["IsWeekend"].eq(1)
    ).astype("int8")

    distance = pd.to_numeric(data.get("CompetitionDistance", np.nan), errors="coerce")
    data["HasCompetitionDistance"] = distance.notna().astype("int8")
    data["CompetitionDistance"] = distance
    info_month = _numeric_column(data, "CompetitionOpenSinceMonth")
    info_year = _numeric_column(data, "CompetitionOpenSinceYear")
    valid_competition_date = (
        info_month.between(1, 12) & info_year.ge(1901) & info_year.le(dates.dt.year)
    )
    if "has_competition_info" in data:
        valid_competition_date &= pd.to_numeric(
            data["has_competition_info"], errors="coerce"
        ).fillna(0).eq(1)
    data["HasCompetitionInfo"] = valid_competition_date.astype("int8")
    age_months = (dates.dt.year - info_year) * 12 + (dates.dt.month - info_month)
    data["CompetitionAgeMonths"] = age_months.where(valid_competition_date)

    promo_year = _numeric_column(data, "Promo2SinceYear")
    promo_week = _numeric_column(data, "Promo2SinceWeek")
    has_promo = data["Promo2"].eq(1) & promo_year.gt(0) & promo_week.between(1, 53)
    if "has_promo2_info" in data:
        has_promo &= pd.to_numeric(data["has_promo2_info"], errors="coerce").fillna(0).eq(1)
    data["HasPromo2Info"] = has_promo.astype("int8")

    # Unknown categories remain explicit categories, not silently imputed with
    # numeric codes. The downstream encoder is fitted on training rows only.
    data["Store"] = data["Store"].astype("string").fillna("Unknown")
    for column in ["StoreType", "Assortment", "StateHoliday", "PromoInterval"]:
        data[column] = data[column].astype("string").fillna("Unknown")
    for column in NUMERIC_FEATURES:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    identity_columns = [
        c for c in ["Date", "Id", "Open"] if c in data.columns and c not in MODEL_FEATURES
    ]
    # Store is already an explicit categorical predictor; Id/Open/Date are
    # identity or policy columns only. Sales and Customers are never copied.
    return data[identity_columns + MODEL_FEATURES].copy()


def build_features(
    history_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    store_df: pd.DataFrame,
    forecast_origin,
) -> pd.DataFrame:
    """Build safe predictors for one forecast origin.

    Args:
        history_df: Historical rows with Store, Date and Sales; every date must
            be on or before ``forecast_origin``. Customers is ignored.
        forecast_df: Future store-day inputs with Store and Date, plus any known
            calendar/promo/holiday/Open fields and optional Id. Dates must be
            strictly after origin and no more than 48 calendar days ahead.
        store_df: One row per Store containing store metadata.
        forecast_origin: Latest date at which historical sales are available.

    Returns:
        DataFrame retaining Store, Date, optional Id and Open (for the
        deterministic closure rule), followed by MODEL_FEATURES. Sales and
        Customers are not included.

    Raises:
        ValueError: For missing required inputs, duplicate keys, historical
            records after origin, or unsupported forecast dates/horizons.
    """
    origin = pd.Timestamp(forecast_origin)
    if pd.isna(origin):
        raise ValueError("forecast_origin must be a valid date")
    origin = origin.normalize()
    _require_columns(history_df, ["Store", "Date", "Sales"], "history_df")
    hist_dates = pd.to_datetime(history_df["Date"], errors="raise").dt.normalize()
    if (hist_dates > origin).any():
        raise ValueError("history_df contains dates after forecast_origin")
    future_dates = pd.to_datetime(forecast_df["Date"], errors="raise").dt.normalize()
    horizon = (future_dates - origin).dt.days
    if (horizon <= 0).any() or (horizon > SUPPORTED_HORIZON_DAYS).any():
        raise ValueError("forecast dates must be 1 to 48 calendar days after forecast_origin")
    return _feature_frame(history_df, forecast_df, store_df)


def build_training_features(
    labeled_df: pd.DataFrame,
    store_df: pd.DataFrame,
) -> pd.DataFrame:
    """Create causal 49-day historical predictors for labeled training rows.

    For every labeled date t, only Sales at t-49 and t-55 through t-49 can
    contribute to historical predictors. This is an internal supervised-data
    helper; use :func:`build_features` for future prediction-time checks.
    """
    return _feature_frame(labeled_df, labeled_df, store_df)
