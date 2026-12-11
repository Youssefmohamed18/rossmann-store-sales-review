"""Read validation charts and model metrics from the latest local training run."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.charts import _style_fig
from src.config import ML_ARTIFACTS_DIR


METRICS_DIR = ML_ARTIFACTS_DIR / "reports" / "metrics"
MODEL_LABELS = {"SeasonalNaive": "Seasonal Naive", "RandomForest": "Random Forest"}


def load_comparison():
    comparison = pd.read_csv(
        METRICS_DIR / "model_comparison.csv",
        usecols=["Model", "FitSeconds", "MAE", "RMSE", "RMSPE", "R2", "Selected", "n_records"],
    )
    selected, = comparison.index[comparison["Selected"].eq(True)]
    baseline, = comparison.index[comparison["Model"].eq("SeasonalNaive")]
    return comparison, comparison.loc[selected], comparison.loc[baseline]


def comparison_table_df(comparison):
    table = comparison[["Model", "FitSeconds", "MAE", "RMSE", "RMSPE", "R2"]].copy()
    table["Model"] = table["Model"].replace(MODEL_LABELS)
    for column in ["FitSeconds", "MAE", "RMSE", "RMSPE"]:
        table[column] = table[column].map("{:,.2f}".format)
    table["R2"] = table["R2"].map("{:.3f}".format)
    return table.rename(columns={"FitSeconds": "Fit sec", "RMSPE": "RMSPE %", "R2": "R²"})


def rmspe_bar(comparison):
    fig = go.Figure(go.Bar(
        x=comparison["Model"].replace(MODEL_LABELS),
        y=comparison["RMSPE"],
        marker_color=["#1d4ed8" if selected else "#94a3b8" for selected in comparison["Selected"]],
        text=comparison["RMSPE"].map("{:.2f}%".format),
        textposition="outside",
    ))
    fig.update_yaxes(title="Validation RMSPE (%)", range=[0, comparison["RMSPE"].max() * 1.2])
    return _style_fig(fig)


def error_slices():
    errors = pd.read_csv(
        METRICS_DIR / "validation_error_analysis.csv",
        usecols=["GroupType", "Group", "RMSPE", "MAE"],
    )
    figures = []
    for group_type, color in [("ActualSalesQuartile", "#0ea5e9"), ("Promotion", "#f59e0b")]:
        group = errors.loc[errors["GroupType"].eq(group_type)]
        fig = px.bar(
            group, x="Group", y="RMSPE", text=group["RMSPE"].map("{:.2f}%".format),
            hover_data={"MAE": ":,.0f"}, color_discrete_sequence=[color],
            labels={"Group": "", "RMSPE": "Validation RMSPE (%)"},
        )
        fig.update_traces(textposition="outside")
        fig.update_yaxes(range=[0, group["RMSPE"].max() * 1.2])
        figures.append(_style_fig(fig, height=300))
    return figures


def feature_importance_chart():
    data = pd.read_csv(METRICS_DIR / "feature_importance.csv", usecols=["Feature", "Importance"])
    top = data.dropna().nlargest(15, "Importance").iloc[::-1]
    fig = px.bar(
        top, x="Importance", y="Feature", orientation="h", color_discrete_sequence=["#1d4ed8"],
        labels={"Importance": "Increase in validation RMSE when shuffled", "Feature": ""},
    )
    return _style_fig(fig, height=420)


def actual_vs_predicted_chart():
    data = pd.read_csv(
        METRICS_DIR / "validation_predictions.csv", usecols=["ActualSales", "PredictedSales"]
    ).dropna()
    sample = data.sample(min(len(data), 5000), random_state=42)
    fig = px.scatter(
        sample, x="ActualSales", y="PredictedSales", opacity=0.35,
        color_discrete_sequence=["#1d4ed8"],
        labels={"ActualSales": "Actual sales", "PredictedSales": "Predicted sales"},
    )
    top = float(sample.max().max())
    fig.add_trace(go.Scatter(
        x=[0, top], y=[0, top], mode="lines",
        line={"color": "#0f172a", "dash": "dash", "width": 1},
        showlegend=False,
    ))
    fig.update_traces(marker={"size": 5}, selector={"mode": "markers"})
    return _style_fig(fig, height=420)
