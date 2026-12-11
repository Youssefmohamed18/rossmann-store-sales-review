"""Load and visualize the saved competition-horizon predictions."""
import numpy as np
import pandas as pd
import plotly.express as px

from src.charts import _style_fig
from src.config import ML_ARTIFACTS_DIR
from src.feature_engineering import SUPPORTED_HORIZON_DAYS


FORECAST_CSV = ML_ARTIFACTS_DIR / "reports" / "metrics" / "test_predictions.csv"


def load_forecasts():
    forecasts = pd.read_csv(
        FORECAST_CSV,
        usecols=["Store", "Date", "PredictedSales"],
        dtype={"Store": "int64", "PredictedSales": "float64"},
    )
    forecasts["Date"] = pd.to_datetime(forecasts["Date"], format="%Y-%m-%d", errors="raise")
    if (
        forecasts.empty
        or forecasts["Date"].isna().any()
        or forecasts["Store"].le(0).any()
        or not np.isfinite(forecasts["PredictedSales"]).all()
        or forecasts["PredictedSales"].lt(0).any()
        or forecasts.duplicated(["Store", "Date"]).any()
    ):
        raise ValueError("Forecasts must contain one valid, nonnegative prediction per store and date.")
    dates = forecasts["Date"]
    if (
        dates.nunique() != SUPPORTED_HORIZON_DAYS
        or (dates.max() - dates.min()).days != SUPPORTED_HORIZON_DAYS - 1
        or not forecasts.groupby("Store").size().eq(SUPPORTED_HORIZON_DAYS).all()
    ):
        raise ValueError("Every forecast store must cover the complete forecast horizon.")
    return forecasts.sort_values(["Store", "Date"], ignore_index=True)


def sales_forecast_chart(forecast):
    figure = px.line(
        forecast,
        x="Date",
        y="PredictedSales",
        markers=True,
        color_discrete_sequence=["#1d4ed8"],
        labels={"PredictedSales": "Predicted sales", "Date": "Forecast date"},
    )
    figure.update_traces(hovertemplate="%{x|%d %b %Y}<br>%{y:,.2f}<extra></extra>")
    return _style_fig(figure, height=370)
