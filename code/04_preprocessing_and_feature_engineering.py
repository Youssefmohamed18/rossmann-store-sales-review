"""Preprocessing and Feature Engineering for the Rossmann Store Sales project.

Run from any folder with: python code/04_preprocessing_and_feature_engineering.py
"""
from pathlib import Path
import sys
from scipy.sparse import csr_matrix, save_npz
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ARTIFACTS_DIR, RAW_DIR, PROCESSED_DIR
from src.helpers import display


train = pd.read_csv(
    PROCESSED_DIR / "train_merged.csv",
    parse_dates=["Date"],
    dtype={"StateHoliday": "string"},
    low_memory=False
)


test = pd.read_csv(
    PROCESSED_DIR / "test_merged.csv",
    parse_dates=["Date"],
    dtype={"StateHoliday": "string"},
    low_memory=False
)


print("Train:", train.shape)
print("Test:", test.shape)
print("Train dates:", train["Date"].min().date(), "to", train["Date"].max().date())
print("Test dates:", test["Date"].min().date(), "to", test["Date"].max().date())
print("Customers in test:", "Customers" in test.columns)


last_date = train["Date"].max()
valid_start = last_date - pd.Timedelta(days=47)
valid_end = last_date
test_stores = set(test["Store"].unique())


train_period = train[train["Date"] < valid_start]
valid_rows = train[
    train["Date"].between(valid_start, valid_end)
    & train["Store"].isin(test_stores)
]


print("Training ends:", train_period["Date"].max().date())
print("Check period:", valid_start.date(), "to", valid_end.date())
print("Stores in check period:", valid_rows["Store"].nunique())
print("Rows:", len(valid_rows), "of", len(test_stores) * 48)


closed_train = train_period[train_period["Open"] == 0]
zero_open_train = train_period[
    (train_period["Open"] == 1) & (train_period["Sales"] == 0)
]
model_rows = train_period[
    (train_period["Open"] == 1) & (train_period["Sales"] > 0)
]


closed_valid = valid_rows[valid_rows["Open"] == 0]
zero_open_valid = valid_rows[
    (valid_rows["Open"] == 1) & (valid_rows["Sales"] == 0)
]
score_valid = valid_rows[valid_rows["Sales"] > 0]


print("Closed training rows:", len(closed_train))
print("Open with zero sales:", len(zero_open_train))
print("Open with positive sales:", len(model_rows))
print("Closed rows in check:", len(closed_valid))
print("Open zero-sales rows in check:", len(zero_open_valid))
print("Rows for RMSPE:", len(score_valid))


store_raw = pd.read_csv(RAW_DIR / "store.csv")
train_stores = train_period["Store"].unique()
median_distance = store_raw.loc[
    store_raw["Store"].isin(train_stores), "CompetitionDistance"
].median()
print("Training-store median distance:", median_distance)


distance = store_raw.set_index("Store")["CompetitionDistance"]
has_distance = distance.notna().astype("int8")


for data in [train, test]:
    data["Year"] = data["Date"].dt.year
    data["Month"] = data["Date"].dt.month
    data["Day"] = data["Date"].dt.day
    data["WeekOfYear"] = data["Date"].dt.isocalendar().week.astype("int16")
    data["DayOfYear"] = data["Date"].dt.day_of_year
    data["IsWeekend"] = data["DayOfWeek"].isin([6, 7]).astype("int8")


for data in [train, test]:
    data["has_competition_distance"] = data["Store"].map(has_distance).astype("int8")
    data["CompetitionDistance"] = data["Store"].map(distance)
    data["CompetitionDistance"] = data["CompetitionDistance"].fillna(median_distance)


for data in [train, test]:
    known = data["has_competition_info"] == 1
    year = data["CompetitionOpenSinceYear"].where(known)
    month = data["CompetitionOpenSinceMonth"].where(known)
    data["CompetitionAgeMonths"] = (
        (data["Date"].dt.year - year) * 12 + data["Date"].dt.month - month
    )


print("Stores with unknown competitor opening dates:",
      train.loc[train["has_competition_info"] == 0, "Store"].nunique())


for data in [train, test]:
    data["IsMonthStart"] = (data["Day"] <= 5).astype("int8")
    data["IsMonthEnd"] = (data["Day"] >= 26).astype("int8")


month_map = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr",
    5: "May", 6: "Jun", 7: "Jul", 8: "Aug",
    9: "Sept", 10: "Oct", 11: "Nov", 12: "Dec"
}

def add_promo2_active(df):
    year = df["Date"].dt.year
    week = df["Date"].dt.isocalendar().week.astype(int)
    started = (
        (df["Promo2"] == 1) &
        (
            (year > df["Promo2SinceYear"]) |
            ((year == df["Promo2SinceYear"]) & (week >= df["Promo2SinceWeek"]))
        )
    )

    month_str = df["Date"].dt.month.map(month_map)
    interval_str = df["PromoInterval"].fillna("")
    in_interval = [
        (m in iv.split(",")) if iv else False
        for m, iv in zip(month_str, interval_str)
    ]

    df["IsPromo2Active"] = (started & pd.Series(in_interval, index=df.index)).astype("int8")
    df["Many_Promos"] = ((df["Promo"] == 1) & (df["IsPromo2Active"] == 1)).astype("int8")
    return df

train = add_promo2_active(train)
test = add_promo2_active(test)


for data in [train, test]:
    data["SchoolHoliday_Weekend"] = ((data["SchoolHoliday"] == 1) & (data["IsWeekend"] == 1)).astype("int8")


train = train.sort_values(["Store", "Date"]).reset_index(drop=True)
test = test.sort_values(["Store", "Date"]).reset_index(drop=True)

combined = pd.concat(
    [train.assign(_is_test=0), test.assign(_is_test=1)],
    ignore_index=True
).sort_values(["Store", "Date"]).reset_index(drop=True)

full_frames = []
for store_id, grp in combined.groupby("Store", sort=False):
    full_idx = pd.date_range(grp["Date"].min(), grp["Date"].max(), freq="D")
    s = grp.set_index("Date").reindex(full_idx)
    s["Store"] = store_id
    s.index.name = "Date"

    hist_sales = s["Sales"].where(s["Sales"] > 0)

    s["Sales_Lag_49"] = hist_sales.shift(49)

    s["Sales_Roll7_Lag49"] = (
        hist_sales.shift(49)
        .rolling(window=7, min_periods=1)
        .mean()
    )

    orig_dates = set(grp["Date"])
    s_back = s.loc[s.index.isin(orig_dates)].reset_index()
    full_frames.append(s_back)

combined_fe = pd.concat(full_frames, ignore_index=True)

train = train.merge(
    combined_fe[["Store", "Date", "Sales_Lag_49", "Sales_Roll7_Lag49"]],
    on=["Store", "Date"],
    how="left"
)
test = test.merge(
    combined_fe[["Store", "Date", "Sales_Lag_49", "Sales_Roll7_Lag49"]],
    on=["Store", "Date"],
    how="left"
)


cols = ["Sales_Lag_49", "Sales_Roll7_Lag49"]
print(train[["Store", "Date", "Sales"] + cols].iloc[45:60])
print(test[cols].isna().mean())


train_model = train[
    (train["Date"] < valid_start)
    & (train["Open"] == 1)
    & (train["Sales"] > 0)
]
valid_model = train[
    train["Date"].between(valid_start, valid_end)
    & train["Store"].isin(test_stores)
    & (train["Sales"] > 0)
]
test_open = test[test["Open"] == 1]
test_closed = test[test["Open"] == 0]


categorical_cols = [
    "Store", "StoreType", "Assortment", "StateHoliday", "PromoInterval"
]
numeric_cols = [
    "DayOfWeek", "Promo", "SchoolHoliday", "Promo2", "has_competition_info",
    "CompetitionAgeMonths", "CompetitionDistance", "has_competition_distance",
    "has_promo2_info", "Year", "Month", "Day", "WeekOfYear", "DayOfYear", "IsWeekend",
    "IsMonthStart","IsMonthEnd","Sales_Lag_49","Sales_Roll7_Lag49","IsPromo2Active",
    "Many_Promos","SchoolHoliday_Weekend"
]
feature_cols = categorical_cols + numeric_cols


X_train = train_model[feature_cols]
y_train = train_model["Sales"]
X_valid = valid_model[feature_cols]
y_valid = valid_model["Sales"]
X_test_open = test_open[feature_cols]


print("Training:", X_train.shape)
print("Check period:", X_valid.shape)
print("Open test rows:", len(X_test_open))
print("Closed test rows (sales = 0):", len(test_closed))
print("Customers used as a feature:", "Customers" in feature_cols)


preprocessor = ColumnTransformer([
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ("numbers", SimpleImputer(strategy="median"), numeric_cols),
])


X_train_ready = preprocessor.fit_transform(X_train)
X_valid_ready = preprocessor.transform(X_valid)
X_test_ready = preprocessor.transform(X_test_open)


print("Train:", X_train_ready.shape)
print("Check:", X_valid_ready.shape)
print("Open test:", X_test_ready.shape)
print("Same number of features:",
      X_train_ready.shape[1] == X_valid_ready.shape[1] == X_test_ready.shape[1])


y_train_log = np.log1p(y_train)
print("Sales median:", y_train.median())
print("Log-sales median:", round(y_train_log.median(), 3))

# Save the prepared data so the ML phase can load it without rerunning this file.
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

for name, matrix in [
    ("X_train", X_train_ready),
    ("X_valid", X_valid_ready),
    ("X_test_open", X_test_ready),
]:
    save_npz(ARTIFACTS_DIR / f"{name}.npz", csr_matrix(matrix), compressed=True)

pd.DataFrame({"Sales": y_train.to_numpy()}).to_csv(
    ARTIFACTS_DIR / "y_train.csv", index=False
)
pd.DataFrame({"Sales": y_valid.to_numpy()}).to_csv(
    ARTIFACTS_DIR / "y_valid.csv", index=False
)

train_model[["Store", "Date"]].reset_index(drop=True).to_csv(
    ARTIFACTS_DIR / "train_rows.csv", index=False
)
valid_model[["Store", "Date"]].reset_index(drop=True).to_csv(
    ARTIFACTS_DIR / "valid_rows.csv", index=False
)
test_open[["Id", "Store", "Date"]].reset_index(drop=True).to_csv(
    ARTIFACTS_DIR / "test_open_rows.csv", index=False
)
test_closed[["Id", "Store", "Date"]].reset_index(drop=True).to_csv(
    ARTIFACTS_DIR / "test_closed_rows.csv", index=False
)

feature_names = preprocessor.get_feature_names_out()
pd.Series(feature_names, name="feature").to_csv(
    ARTIFACTS_DIR / "feature_names.csv", index=False
)
joblib.dump(preprocessor, ARTIFACTS_DIR / "preprocessor.joblib", compress=3)

print("Prepared ML files saved to:", ARTIFACTS_DIR)
print("Saved matrices: X_train, X_valid, X_test_open")
