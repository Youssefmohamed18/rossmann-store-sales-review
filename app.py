import os

import dash_bootstrap_components as dbc
from plotly.basedatatypes import BaseFigure
from dash import ClientsideFunction, Dash, Input, Output, State, callback, clientside_callback, dcc, html, no_update

from src import charts as ch, ml_charts as ml
from src import forecast_charts as fc
from src.config import PROJECT_ROOT
from src.feature_engineering import LAG_DAYS, MODEL_FEATURES, SUPPORTED_HORIZON_DAYS

app = Dash(
    __name__,
    assets_folder=str(PROJECT_ROOT / "assets"),
    compress=True,
    external_stylesheets=[dbc.themes.BOOTSTRAP],
    title="Rossmann Sales Dashboard",
)
server = app.server


# ── Small layout helpers ──────────────────────────────────────────────
def kpi_card(label, kpi_id, accent="#1d4ed8"):
    return dbc.Card(
        body=True,
        className="dashboard-card kpi-card h-100",
        style={"borderTopColor": accent},
        children=[
            html.Div(label, className="text-muted small fw-semibold text-uppercase"),
            html.Div(id=kpi_id, className="fs-3 fw-bold mt-1 kpi-value"),
        ],
    )


def static_kpi_card(label, value, accent="#1d4ed8"):
    """KPI card with a fixed value (used for ML results)."""
    return dbc.Card(
        body=True,
        className="dashboard-card kpi-card h-100",
        style={"borderTopColor": accent},
        children=[
            html.Div(label, className="text-muted small fw-semibold text-uppercase"),
            html.Div(value, className="fs-3 fw-bold mt-1 kpi-value"),
        ],
    )


def chart_card(title, fig, question, note=None):
    if isinstance(fig, BaseFigure):
        fig.update_xaxes(automargin=True)
        fig.update_yaxes(automargin=True)
        body = dcc.Graph(
            figure=fig,
            responsive=True,
            className="dashboard-plot",
            style={"height": "var(--dashboard-plot-height)"},
            config={"displayModeBar": False},
        )
    elif isinstance(fig, dbc.Table):
        body = html.Div(fig, className="dashboard-table")
    else:
        body = fig

    children = [
        html.H6(title, className="fw-bold mb-0"),
        html.Small(question, className="text-muted d-block mb-2"),
        body,
    ]
    if note:
        children.append(html.Small(note, className="text-secondary d-block mt-1 fst-italic"))
    return dbc.Card(body=True, className="dashboard-card dashboard-chart-card", children=children)


def row(*cards):
    return dbc.Row(
        [dbc.Col(card, xs=6, lg=12 // len(cards)) for card in cards],
        className="g-3 mb-3",
    )


def chart_row(*cards):
    return html.Div(
        cards,
        className="dashboard-chart-grid" + (" dashboard-chart-grid-pair" if len(cards) > 1 else ""),
    )


# ── Layout ────────────────────────────────────────────────────────────
filters = dbc.Card(
    body=True,
    className="dashboard-card dashboard-filters mb-3",
    children=[
        dbc.Row(
            className="g-3 align-items-center",
            children=[
                dbc.Col(
                    [
                        html.Label("Store Type", className="form-label small fw-semibold text-muted mb-1"),
                        dcc.Dropdown(
                            id="f-store-type",
                            maxHeight=260,
                            options=[{"label": x, "value": x} for x in ch.STORE_TYPES],
                            multi=True,
                            placeholder="All store types",
                        ),
                    ],
                    md=4,
                ),
                dbc.Col(
                    [
                        html.Label("Assortment", className="form-label small fw-semibold text-muted mb-1"),
                        dcc.Dropdown(
                            id="f-assortment",
                            maxHeight=260,
                            options=[{"label": x, "value": x} for x in ch.ASSORTMENTS],
                            multi=True,
                            placeholder="All assortments",
                        ),
                    ],
                    md=4,
                ),
                dbc.Col(
                    [
                        html.Label("Date Range", className="form-label small fw-semibold text-muted mb-1"),
                        dcc.DatePickerRange(
                            id="f-date",
                            min_date_allowed=ch.MIN_DATE,
                            max_date_allowed=ch.MAX_DATE,
                            start_date=ch.MIN_DATE,
                            end_date=ch.MAX_DATE,
                            display_format="YYYY-MM-DD",
                        ),
                    ],
                    md=4,
                ),
            ],
        ),
        html.Small(
            "Note: EDA metrics & charts focus on open store days (Open = 1). "
            "These filters apply to EDA only. Forecasting uses its own store selector.",
            className="text-muted d-block mt-2",
        ),
    ],
)

app.layout = dbc.Container(
    fluid=True,
    className="py-3 px-md-4",
    children=[
        dcc.Store(id="kpi-store"),
        html.Div(
            className="hero-banner mb-3 d-flex flex-wrap justify-content-between align-items-center gap-2",
            children=[
                html.Div(
                    children=[
                        html.H2(
                            "ROSSMANN · Store Sales Dashboard",
                            className="fw-bold mb-1",
                        ),
                        html.Div(
                            "Historical sales, forecasting features and model validation",
                            className="opacity-75 small",
                        ),
                    ]
                ),
                html.Span(
                    f"{len(MODEL_FEATURES)} Shared Features · {LAG_DAYS}-Day Sales Lag",
                    className="hero-badge",
                ),
            ],
        ),
        filters,
        row(
            kpi_card("Open Rows", "kpi-rows", "#1d4ed8"),
            kpi_card("Active Stores", "kpi-stores", "#0ea5e9"),
            kpi_card("Mean Sales", "kpi-mean-sales", "#10b981"),
            kpi_card("Promo Share", "kpi-promo-share", "#f59e0b"),
        ),
        dbc.Tabs(
            id="tabs",
            active_tab="overview",
            className="mb-3",
            children=[
                dbc.Tab(label="📊 Overview", tab_id="overview"),
                dbc.Tab(label="🏷️ Promos & Holidays", tab_id="promos"),
                dbc.Tab(label="⏳ Lags & ML Prep", tab_id="lags"),
                dbc.Tab(label="🤖 ML Results", tab_id="ml"),
                dbc.Tab(label="Forecasting", tab_id="forecast"),
            ],
        ),
        dcc.Loading(
            type="dot",
            color="#1d4ed8",
            children=html.Div(id="tab-content"),
        ),
        html.Div(
            id="forecast-panel",
            hidden=True,
            children=[
                dbc.Card(
                    body=True,
                    className="dashboard-card mb-3",
                    children=[
                        html.Label("Forecast store", htmlFor="forecast-store", className="form-label fw-semibold"),
                        dbc.Select(id="forecast-store", placeholder="Choose a forecast store"),
                        html.Small(
                            "Saved Rossmann competition forecasts. The dates belong to the original test period.",
                            className="text-muted d-block mt-2",
                        ),
                    ],
                ),
                html.Div(id="forecast-status", role="status"),
                dcc.Loading(type="dot", color="#1d4ed8", children=html.Div(id="forecast-results")),
            ],
        ),
    ],
)

FILTERS = [
    Input("f-store-type", "value"),
    Input("f-assortment", "value"),
    Input("f-date", "start_date"),
    Input("f-date", "end_date"),
]


# ── ML tab ────────────────────────────────────────────────────────────
def ml_tab():
    try:
        comparison, selected, baseline = ml.load_comparison()
        importance = ml.feature_importance_chart()
        actual_vs_predicted = ml.actual_vs_predicted_chart()
        quartile_error, promo_error = ml.error_slices()
    except FileNotFoundError:
        return dbc.Alert(
            "Run python code/05_machine_learning.py to generate the validation results for this tab.",
            color="info",
        )
    except (OSError, ValueError):
        app.logger.exception("Could not read the training results")
        return dbc.Alert("Validation results could not be read. Check the phase 5 output files.", color="warning")

    improvement = 1 - selected["RMSPE"] / baseline["RMSPE"]
    table = dbc.Table.from_dataframe(
        ml.comparison_table_df(comparison),
        striped=True,
        hover=True,
        size="sm",
        className="mb-0 small",
    )
    return [
        row(
            static_kpi_card("Selected Model", selected["Model"], "#1d4ed8"),
            static_kpi_card("Validation RMSPE", f"{selected['RMSPE']:.2f}%", "#10b981"),
            static_kpi_card("Seasonal Naive RMSPE", f"{baseline['RMSPE']:.2f}%", "#94a3b8"),
            static_kpi_card("Improvement vs Baseline", f"{improvement:.2%}", "#f59e0b"),
        ),
        chart_row(
            chart_card(
                "Model Comparison",
                table,
                f"Same {selected['n_records']:,} chronological validation rows for every model",
                note=(
                    "Selection uses the fastest fit within 5% relative RMSPE of the lowest candidate error."
                ),
            ),
            chart_card(
                "RMSPE by Model",
                ml.rmspe_bar(comparison),
                "How far is each model from the Seasonal Naive baseline?",
            ),
        ),
        chart_row(
            chart_card(
                "Feature Importance",
                importance,
                "Which features does the model rely on most?",
                note="Permutation importance on a validation sample – model reliance, not causal impact.",
            ),
            chart_card(
                "Actual vs Predicted",
                actual_vs_predicted,
                "How close are predictions to real sales? (5,000-row sample)",
            ),
        ),
        chart_row(
            chart_card(
                "RMSPE by Actual-Sales Quartile",
                quartile_error,
                "Where does the model struggle?",
                note="Q1 includes the closed-store rows (zero actuals are excluded from RMSPE, not from MAE).",
            ),
            chart_card(
                "RMSPE: Promo vs No Promo",
                promo_error,
                "Is the error different on promo days?",
                note="Descriptive error slices, not a causal claim.",
            ),
        ),
        dbc.Alert(
            "Validation window: 2015-06-14 → 2015-07-31 (48 days, 856 stores). "
            "The official test set has no Sales labels, so no test metrics are reported; "
            "RMSPE is calculated on rows with positive actual sales.",
            color="info",
            className="dashboard-card",
        ),
    ]


# ── Callbacks ─────────────────────────────────────────────────────────
@callback(Output("kpi-store", "data"), *FILTERS)
def update_kpis(store_types, assortments, start_date, end_date):
    data = ch.filter_data(store_types, assortments, [start_date, end_date], open_only=True)
    if data.empty:
        return ["0", "0", "–", "–"]
    promo_share = f"{(data['Promo'] == 1).mean():.0%}" if "Promo" in data.columns else "–"
    return [
        f"{len(data):,}",
        f"{data['Store'].nunique():,}" if "Store" in data.columns else "–",
        f"{data['Sales'].mean():,.0f}",
        promo_share,
    ]


# assets/counter.js animates the 4 KPI values stored in kpi-store
clientside_callback(
    ClientsideFunction(namespace="kpi", function_name="animate"),
    Output("kpi-rows", "children"),
    Output("kpi-stores", "children"),
    Output("kpi-mean-sales", "children"),
    Output("kpi-promo-share", "children"),
    Input("kpi-store", "data"),
)


@callback(
    Output("forecast-panel", "hidden"),
    Output("forecast-store", "options"),
    Output("forecast-store", "value"),
    Output("forecast-status", "children"),
    Input("tabs", "active_tab"),
    State("forecast-store", "value"),
)
def show_forecast_tab(tab, selected_store):
    if tab != "forecast":
        return True, no_update, no_update, no_update

    try:
        stores = fc.load_forecasts()["Store"].astype(str).unique().tolist()
    except FileNotFoundError:
        return False, [], None, dbc.Alert(
            "Saved forecasts are unavailable. Run phase 5 to generate test_predictions.csv.",
            color="info",
        )
    except (OSError, ValueError):
        app.logger.exception("Could not read the saved forecasts")
        return False, [], None, dbc.Alert(
            "Saved forecasts could not be read. Check the phase 5 forecast file.",
            color="warning",
        )
    options = [{"label": store, "value": store} for store in stores]
    current = selected_store if selected_store in stores else stores[0]
    return False, options, current, None


@callback(Output("forecast-results", "children"), Input("forecast-store", "value"), prevent_initial_call=True)
def render_store_forecast(store):
    if store is None or store == "":
        return None
    try:
        store = int(store)
    except (TypeError, ValueError):
        return dbc.Alert("Choose a valid store number.", color="info")
    try:
        forecasts = fc.load_forecasts()
    except (OSError, ValueError):
        app.logger.exception("Could not read the saved forecasts")
        return dbc.Alert("Saved forecasts could not be read. Check the phase 5 forecast file.", color="warning")

    forecast = forecasts.loc[forecasts["Store"].eq(store), ["Date", "PredictedSales"]]
    if forecast.empty:
        return dbc.Alert("This store has no saved forecast.", color="info")

    first, last = forecast["Date"].iloc[[0, -1]]
    daily = forecast.assign(
        Date=forecast["Date"].dt.strftime("%Y-%m-%d"),
        PredictedSales=forecast["PredictedSales"].map("{:,.2f}".format),
    ).rename(columns={"PredictedSales": "Predicted sales"})
    table = dbc.Table.from_dataframe(daily, striped=True, size="sm", className="mb-0")
    return [
        html.Div(
            chart_card(
                f"Store {store} · {len(forecast)}-day sales forecast",
                fc.sales_forecast_chart(forecast),
                f"{first:%d %b %Y} to {last:%d %b %Y}",
            ),
            className="mb-3",
        ),
        chart_card("Daily predictions", table, "Predicted sales by date"),
    ]


@callback(Output("tab-content", "children"), Input("tabs", "active_tab"), *FILTERS)
def render_tab(tab, store_types, assortments, start_date, end_date):
    # ML results are fixed (validation window) – they don't depend on the filters
    if tab == "ml":
        return ml_tab()
    if tab == "forecast":
        return None

    data = ch.filter_data(store_types, assortments, [start_date, end_date], open_only=True)
    if data.empty:
        return dbc.Alert("No rows match these filters.", color="secondary", className="dashboard-card")

    if tab == "overview":
        return [
            chart_row(
                chart_card(
                    "Sales by Day of Week",
                    ch.sales_by_dow_bar(data),
                    "How do sales vary across the week?",
                ),
                chart_card(
                    "Monthly Sales Trend",
                    ch.monthly_sales_line(data),
                    "How does monthly average sales move over time?",
                    note="Keep store coverage gaps (e.g., H2 2014 & partial 2015) in mind when comparing months.",
                ),
            ),
            chart_card(
                "Sales by Store Type",
                ch.store_type_box(data),
                "How does sales distribution differ across store types?",
                note="Boxes use all filtered open days. Whiskers extend to observations within 1.5 times the interquartile range.",
            ),
        ]

    if tab == "promos":
        return [
            chart_row(
                chart_card(
                    "Sales by Promotion Flag",
                    ch.promo_comparison_bar(data),
                    "Mean open-day sales by daily promotion and Promo2 flags",
                    note="Historical comparisons show association. Promo2 intervals indicate renewal months.",
                ),
                chart_card(
                    "Calendar & Holiday Flags",
                    ch.calendar_features_bar(data),
                    "IsMonthStart, IsMonthEnd, SchoolHoliday & Weekend",
                ),
            )
        ]

    # tab == "lags"
    missing_lag = f"{data['Sales_Lag_49'].isna().mean():.1%}" if "Sales_Lag_49" in data.columns else "N/A"
    return [
        chart_card(
            "Actual Sales vs Sales_Lag_49",
            ch.lag49_scatter(data),
            f"{LAG_DAYS}-day lag for a {SUPPORTED_HORIZON_DAYS}-day forecast horizon · Missing in this selection: {missing_lag}",
            note="The lag uses observed sales, including recorded zeros. Missing store dates remain missing.",
        ),
        dbc.Alert(
            "Model results (RMSPE, feature importance, actual vs predicted) are in the 🤖 ML Results tab.",
            color="info",
            className="dashboard-card",
        ),
    ]


if __name__ == "__main__":
    app.run(
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8050")),
        debug=False,
    )