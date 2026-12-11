import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import STORE_RAW, TRAIN_MERGED
from src.feature_engineering import build_training_features

PALETTE = ["#1d4ed8", "#0ea5e9", "#f59e0b", "#10b981", "#6366f1", "#ec4899"]


def _style_fig(fig, height=320):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(248,250,252,0.7)",
        margin=dict(t=24, b=24, l=24, r=20),
        height=height,
        font=dict(color="#0f172a", size=12),
        hovermode="closest",
        transition=dict(duration=450, easing="cubic-in-out"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#cbd5e1")
    fig.update_yaxes(gridcolor="#e2e8f0", zeroline=False)
    return fig


def load_data() -> pd.DataFrame:
    raw = pd.read_csv(
        TRAIN_MERGED, parse_dates=["Date"], dtype={"StateHoliday": "string"}, low_memory=False
    )
    stores = pd.read_csv(STORE_RAW)
    features = build_training_features(raw, stores)
    historical = raw[[
        "Store", "Date", "DayOfWeek", "Open", "Sales", "StoreType",
        "Assortment", "Promo", "SchoolHoliday",
    ]].copy()
    for column in [
        "Promo2Established", "Promo2RenewalMonth", "Promo_x_Promo2Established",
        "IsMonthStart", "IsMonthEnd", "SchoolHoliday_Weekend", "Sales_Lag_49",
    ]:
        historical[column] = features[column].to_numpy()
    return historical


DF = load_data()

STORE_TYPES = sorted(DF["StoreType"].dropna().unique().tolist()) if "StoreType" in DF.columns else []
ASSORTMENTS = sorted(DF["Assortment"].dropna().unique().tolist()) if "Assortment" in DF.columns else []
MIN_DATE = DF["Date"].min().date()
MAX_DATE = DF["Date"].max().date()


def filter_data(store_types, assortments, date_range, open_only=True) -> pd.DataFrame:
    d = DF
    mask = pd.Series(True, index=d.index)
    if open_only and "Open" in d.columns:
        mask &= d["Open"] == 1
    if store_types and "StoreType" in d.columns:
        mask &= d["StoreType"].isin(store_types)
    if assortments and "Assortment" in d.columns:
        mask &= d["Assortment"].isin(assortments)
    if date_range and len(date_range) == 2 and date_range[0] and date_range[1]:
        start_dt = pd.to_datetime(date_range[0])
        end_dt = pd.to_datetime(date_range[1])
        mask &= (d["Date"] >= start_dt) & (d["Date"] <= end_dt)
    return d.loc[mask]


# ── Charts ────────────────────────────────────────────────────────────
def monthly_sales_line(df: pd.DataFrame):
    monthly = df.set_index("Date")["Sales"].resample("ME").mean().reset_index()
    fig = px.line(
        monthly,
        x="Date",
        y="Sales",
        markers=True,
        labels={"Sales": "Avg Daily Sales", "Date": "Month"},
        color_discrete_sequence=["#1d4ed8"],
    )
    fig.update_traces(line=dict(width=3), marker=dict(size=7, color="#0ea5e9"))
    return _style_fig(fig, height=320)


def sales_by_dow_bar(df: pd.DataFrame):
    dow_map = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun"}
    order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    g = df.groupby("DayOfWeek", as_index=False)["Sales"].mean()
    g["DayName"] = g["DayOfWeek"].map(dow_map).fillna(g["DayOfWeek"].astype(str))
    fig = px.bar(
        g,
        x="DayName",
        y="Sales",
        color="DayName",
        category_orders={"DayName": order},
        color_discrete_sequence=PALETTE,
        labels={"Sales": "Avg Sales", "DayName": "Day of Week"},
    )
    fig.update_layout(showlegend=False)
    return _style_fig(fig, height=320)


def store_type_box(df: pd.DataFrame):
    fig = go.Figure()
    for index, (store_type, sales) in enumerate(df.groupby("StoreType")["Sales"]):
        first, median, third = sales.quantile([0.25, 0.5, 0.75])
        whisker_distance = 1.5 * (third - first)
        within_fences = sales.between(first - whisker_distance, third + whisker_distance)
        fig.add_trace(go.Box(
            name=str(store_type), q1=[first], median=[median], q3=[third],
            lowerfence=[sales[within_fences].min()], upperfence=[sales[within_fences].max()],
            marker_color=PALETTE[index % len(PALETTE)], boxpoints=False,
        ))
    fig.update_layout(xaxis_title="Store Type", yaxis_title="Sales", showlegend=False)
    return _style_fig(fig, height=340)


def promo_comparison_bar(df: pd.DataFrame):
    rows = []
    for col, label in [
        ("Promo", "Promo"),
        ("Promo2Established", "Promo2 established"),
        ("Promo2RenewalMonth", "Promo2 renewal month"),
        ("Promo_x_Promo2Established", "Daily Promo + established Promo2"),
    ]:
        if col in df.columns:
            for val, grp in df.groupby(col):
                rows.append({
                    "Feature": label,
                    "State": f"Flag = {int(val)}",
                    "AvgSales": grp["Sales"].mean(),
                })
    comp = pd.DataFrame(rows)
    fig = px.bar(
        comp,
        x="Feature",
        y="AvgSales",
        color="State",
        barmode="group",
        color_discrete_sequence=["#94a3b8", "#f59e0b"],
        labels={"AvgSales": "Avg Sales"},
    )
    return _style_fig(fig, height=320)


def calendar_features_bar(df: pd.DataFrame):
    cols = [c for c in ["IsMonthStart", "IsMonthEnd", "SchoolHoliday", "SchoolHoliday_Weekend"] if c in df.columns]
    rows = []
    for c in cols:
        m1 = df.loc[df[c] == 1, "Sales"].mean()
        m0 = df.loc[df[c] == 0, "Sales"].mean()
        rows.append({"Feature": c, "Flag = 1": m1, "Flag = 0": m0})
    melted = pd.DataFrame(rows).melt(id_vars="Feature", var_name="State", value_name="AvgSales")
    fig = px.bar(
        melted,
        x="Feature",
        y="AvgSales",
        color="State",
        barmode="group",
        color_discrete_sequence=["#1d4ed8", "#38bdf8"],
        labels={"AvgSales": "Avg Sales"},
    )
    return _style_fig(fig, height=320)


def lag49_scatter(df: pd.DataFrame):
    needed = ["Sales", "Sales_Lag_49"]
    if not set(needed).issubset(df.columns):
        return _style_fig(px.bar(title="Sales_Lag_49 not available"), height=340)
    sub = df[needed].dropna()
    if sub.empty:
        return _style_fig(px.scatter(title="No lag history in this selection"), height=340)
    if len(sub) > 15000:
        sub = sub.sample(15000, random_state=42)
    fig = px.scatter(
        sub,
        x="Sales_Lag_49",
        y="Sales",
        opacity=0.35,
        color_discrete_sequence=["#1d4ed8"],
        labels={"Sales_Lag_49": "Sales Lag 49", "Sales": "Actual Sales"},
    )
    fig.update_traces(marker=dict(size=6))
    return _style_fig(fig, height=340)