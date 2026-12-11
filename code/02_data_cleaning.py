"""Data Cleaning for the Rossmann Store Sales project.

Run from any folder with: python code/02_data_cleaning.py
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import RAW_DIR, PROCESSED_DIR
from src.helpers import display


pd.set_option("display.max_columns", None)


train = pd.read_csv(RAW_DIR / "train.csv", low_memory=False, dtype={"StateHoliday": "string"})
store = pd.read_csv(RAW_DIR / "store.csv")
test = pd.read_csv(RAW_DIR / "test.csv", dtype={"StateHoliday": "string"})


train["Date"] = pd.to_datetime(train["Date"])
test["Date"] = pd.to_datetime(test["Date"])
print("Train:", train.shape, "Store:", store.shape, "Test:", test.shape)


all_dates = pd.date_range(train["Date"].min(), train["Date"].max(), freq="D")
n_dates = len(all_dates)
n_stores = store["Store"].nunique()

print("Calendar days from first to last date:", n_dates)
print("Distinct dates actually in train :", train["Date"].nunique())
print("Every calendar day appears at least once:",
      set(all_dates) == set(train["Date"].unique()))
print("Expected store-days:", n_stores * n_dates,
      "Rows in train:", len(train),
      "Absent:", n_stores * n_dates - len(train))


rows_per_store = train.groupby("Store").size()
absent_per_store = (n_dates - rows_per_store)
print("\nStores with at least one absent day:", (absent_per_store > 0).sum())
print("Absent days per store (only stores with absences):")
print(absent_per_store[absent_per_store > 0].describe())
print("\nTop 10 stores by absent days:")
print(absent_per_store.sort_values(ascending=False).head(10))


stores_per_date = train.groupby("Date").size()
absent_per_date = (n_stores - stores_per_date)
print("\nDates with at least one absent store:", (absent_per_date > 0).sum(), "of", n_dates)
print("Top 10 dates by number of absent stores:")
print(absent_per_date.sort_values(ascending=False).head(10))
print("\nFirst and last date with any absence:",
      absent_per_date[absent_per_date > 0].index.min().date(), "->",
      absent_per_date[absent_per_date > 0].index.max().date())


all_dates = pd.date_range(train["Date"].min(), train["Date"].max(), freq="D")
gap_start, gap_end = pd.Timestamp("2014-07-01"), pd.Timestamp("2014-12-31")


rows_per_store = train.groupby("Store").size()
absent_per_store = len(all_dates) - rows_per_store
affected = sorted(absent_per_store[absent_per_store == 184].index.tolist())
print("Affected stores:", len(affected))


aff = train[train["Store"].isin(affected)]
before = aff[aff["Date"] < gap_start]
inside = aff[(aff["Date"] >= gap_start) & (aff["Date"] <= gap_end)]
after = aff[aff["Date"] > gap_end]


days_before = (gap_start - all_dates.min()).days
days_gap = (gap_end - gap_start).days + 1
days_after = (all_dates.max() - gap_end).days
print(f"Calendar days -> before: {days_before} | gap: {days_gap} | after: {days_after}")
print("Rows inside gap window:", len(inside))


counts = pd.DataFrame({
    "rows_before": before.groupby("Store").size(),
    "unique_dates_before": before.groupby("Store")["Date"].nunique(),
    "rows_after": after.groupby("Store").size(),
    "unique_dates_after": after.groupby("Store")["Date"].nunique(),
}).reindex(affected)


print("Complete days before gap:", (counts["rows_before"] == days_before).sum())
print("Complete days after gap:", (counts["rows_after"] == days_after).sum())
print("Last date before gap:", before.groupby("Store")["Date"].max().dt.date.value_counts().to_dict())
print("First date after gap:", after.groupby("Store")["Date"].min().dt.date.value_counts().to_dict())


meta = store.assign(group=np.where(store["Store"].isin(affected), "affected", "other"))
print("\nGroup sizes:", meta["group"].value_counts().to_dict())


for col in ["StoreType", "Assortment", "Promo2", "PromoInterval"]:
    labels = meta[col].fillna("(missing)").astype(str)
    n = pd.crosstab(labels, meta["group"]).add_suffix("_n")
    pct = (pd.crosstab(labels, meta["group"], normalize="columns") * 100).round(1).add_suffix("_pct")
    print(f"\n{col}")
    print(pd.concat([n, pct], axis=1).to_string())


promo2 = meta[meta["Promo2"] == 1]
print("\n--- Promo2SinceYear (Promo2 = 1 only) ---")
p_n = pd.crosstab(promo2["Promo2SinceYear"].astype(str), promo2["group"]).add_suffix("_n")
p_pct = (pd.crosstab(promo2["Promo2SinceYear"].astype(str), promo2["group"], normalize="columns") * 100).round(1).add_suffix("_pct")
print(pd.concat([p_n, p_pct], axis=1).to_string())


comp_cols = ["CompetitionDistance", "CompetitionOpenSinceMonth", "CompetitionOpenSinceYear"]
print("\nMissing competition values per group:")
print(meta.groupby("group")[comp_cols].apply(lambda d: d.isna().sum()))
print("\nCompetitionDistance by group:")
print(meta.groupby("group")["CompetitionDistance"].agg(["count", "min", "median", "mean", "max"]).round(1))


test_stores = set(test["Store"])
aff_set = set(affected)
test_rows = test[test["Store"].isin(aff_set)].groupby("Store").size()
print(f"\nAffected stores in test: {len(aff_set & test_stores)} of {len(aff_set)} ({test_rows.sum()} of {len(test)} rows)")


open_rows = train[train["Open"] == 1]
zero_open = open_rows[open_rows["Sales"] == 0]
print("Open rows:", len(open_rows), "| zero-sales open rows:", len(zero_open),
      "| stores:", zero_open["Store"].nunique())


def share(df, col):
    return (df[col].value_counts(normalize=True) * 100).round(1)

for col in ["DayOfWeek", "Promo", "StateHoliday", "SchoolHoliday"]:
    comp = pd.concat([share(zero_open, col).rename("zero_sales_%"),
                      share(open_rows, col).rename("all_open_%"),
                      zero_open[col].value_counts().rename("zero_sales_n")], axis=1).fillna(0)
    print(f"\n{col}")
    print(comp.sort_index().to_string())

print("\nZero-sales open rows per year-month:")
print(zero_open["Date"].dt.to_period("M").value_counts().sort_index().to_string())


t = train.sort_values(["Store", "Date"]).reset_index(drop=True)
g = t.groupby("Store")
for c in ["Open", "Sales", "Date"]:
    t[f"prev_{c}"] = g[c].shift(1)
    t[f"next_{c}"] = g[c].shift(-1)
z = t[(t["Open"] == 1) & (t["Sales"] == 0)].copy()
z["prev_adjacent"] = (z["Date"] - z["prev_Date"]).dt.days == 1
z["next_adjacent"] = (z["next_Date"] - z["Date"]).dt.days == 1


print("\nPrevious row is the previous calendar day:", z["prev_adjacent"].sum(), "of", len(z))
print("Next row is the next calendar day :", z["next_adjacent"].sum(), "of", len(z))
print("Previous day Open:", z["prev_Open"].value_counts(dropna=False).to_dict())
print("Next day Open :", z["next_Open"].value_counts(dropna=False).to_dict())
print("Previous day also open with zero sales:",
      ((z["prev_Open"] == 1) & (z["prev_Sales"] == 0)).sum())
print("Next day also open with zero sales :",
      ((z["next_Open"] == 1) & (z["next_Sales"] == 0)).sum())
print("Median Sales on the day before (open neighbors only):",
      z.loc[z["prev_Open"] == 1, "prev_Sales"].median())
print("Median Sales on the day after  (open neighbors only):",
      z.loc[z["next_Open"] == 1, "next_Sales"].median())


zero_stores = zero_open["Store"].unique()
typical = (open_rows[open_rows["Sales"] > 0].groupby("Store")["Sales"].median())
closed_share = train.groupby("Store")["Open"].apply(lambda s: (s == 0).mean())
print("\nMedian open-day Sales per store (excluding zero days):")
print(pd.concat([typical[zero_stores].describe().rename("the_41_stores"),
                 typical.describe().rename("all_stores")], axis=1).round(1).to_string())
print("\nShare of closed days per store:")
print(pd.concat([closed_share[zero_stores].describe().rename("the_41_stores"),
                 closed_share.describe().rename("all_stores")], axis=1).round(3).to_string())


print("\nCustomers on the 54 rows -> equal to 0:", (zero_open["Customers"] == 0).sum(),
      "| greater than 0:", (zero_open["Customers"] > 0).sum())
print("Open rows with Customers == 0 (any Sales):", (open_rows["Customers"] == 0).sum())
print("  of those, with Sales > 0:", ((open_rows["Customers"] == 0) & (open_rows["Sales"] > 0)).sum())


per_store = zero_open["Store"].value_counts()
per_date = zero_open["Date"].value_counts()
print("Stores with 1 / 2 / 3 rows:", per_store.value_counts().sort_index().to_dict())
print("Dates with >1 store:", {str(d.date()): int(n) for d, n in per_date[per_date > 1].sort_index().items()})
print("Overlap with the 180 gap stores:", len(set(zero_stores) & set(affected)))


cols = ["Store", "Date", "DayOfWeek", "Promo", "StateHoliday", "SchoolHoliday",
        "Customers", "prev_Open", "prev_Sales", "next_Open", "next_Sales"]
display(z[cols].sort_values("Date").assign(Date=lambda d: d["Date"].dt.date)
        .reset_index(drop=True))


cases = [(948, "2013-04-25"), (1100, "2014-04-29")]
context_cols = ["Date", "DayOfWeek", "Open", "Sales", "Customers", "Promo", "StateHoliday", "SchoolHoliday"]

for store_id, target_str in cases:
    target_date = pd.Timestamp(target_str)
    start_date = target_date - pd.Timedelta(days=7)
    end_date = target_date + pd.Timedelta(days=7)

    print(f"\nStore {store_id} | {target_date.date()}")
    context = train[
        (train["Store"] == store_id) &
        (train["Date"].between(start_date, end_date))
    ].sort_values("Date")
    display(context[context_cols].assign(Date=lambda df: df["Date"].dt.date).reset_index(drop=True))

    store_rows = train[train["Store"] == store_id]
    print("Open days with zero sales:", ((store_rows["Open"] == 1) & (store_rows["Sales"] == 0)).sum())
    print("Open days with zero customers:", ((store_rows["Open"] == 1) & (store_rows["Customers"] == 0)).sum())


closed = train[train["Open"] == 0]
print("Closed-day rows:", len(closed))
print("Stores with closed-day rows:", closed["Store"].nunique())
print("Date range:", closed["Date"].min().date(), "to", closed["Date"].max().date())


print("Closed rows with Sales = 0:", (closed["Sales"] == 0).sum())
print("Closed rows with Customers = 0:", (closed["Customers"] == 0).sum())
print("Closed rows with positive Sales:", (closed["Sales"] > 0).sum())
print("Closed rows with positive Customers:", (closed["Customers"] > 0).sum())


for col in ["DayOfWeek", "StateHoliday", "SchoolHoliday"]:
    print(col)
    print(closed[col].value_counts(dropna=False).sort_index())


print("StateHoliday across all training records")
print(train["StateHoliday"].value_counts(dropna=False).sort_index())


print("\nClosed days: DayOfWeek x StateHoliday")
print(pd.crosstab(closed["DayOfWeek"], closed["StateHoliday"], margins=True))


missing_open = test[test["Open"].isna()]
store_622 = train[train["Store"] == 622]

print("Store 622 historical Open rate by DayOfWeek")
print(store_622.groupby("DayOfWeek")["Open"].agg(["count", "sum", "mean"]).round(3))

print("\nStore 622 last 15 training records")
display(
    store_622.sort_values("Date")[["Date", "DayOfWeek", "Open", "Sales", "Customers"]].tail(15)
)


print("Missing Open by weekday:")
print(missing_open["DayOfWeek"].value_counts().sort_index())
print("Missing Open by Promo:")
print(missing_open["Promo"].value_counts().sort_index())


same_dates = test[test["Date"].isin(missing_open["Date"])]
comparison = same_dates.groupby("Date")["Open"].agg(
    total="size",
    open_stores=lambda x: (x == 1).sum(),
    closed_stores=lambda x: (x == 0).sum(),
    missing=lambda x: x.isna().sum(),
)
print(comparison)


print("\nStore 622 test records")
display(
    test[test["Store"] == 622]
    .sort_values("Date")[["Date", "DayOfWeek", "Open", "Promo", "StateHoliday", "SchoolHoliday"]]
)


metadata_cols = [
    "CompetitionDistance", "CompetitionOpenSinceMonth", "CompetitionOpenSinceYear",
    "Promo2SinceWeek", "Promo2SinceYear", "PromoInterval"
]
print("Missing values in store.csv:")
print(store[metadata_cols].isna().sum())

print("\nMissing CompetitionDistance:")
display(store.loc[store["CompetitionDistance"].isna(), ["Store", "StoreType", "Assortment", "Promo2"]])


both_missing = (store["CompetitionOpenSinceMonth"].isna() & store["CompetitionOpenSinceYear"].isna()).sum()
print("Competition month & year missing together:", both_missing)

print("\nMissing Promo2 fields by Promo2 status:")
for col in ["Promo2SinceWeek", "Promo2SinceYear", "PromoInterval"]:
    print(f"{col}:", store.groupby("Promo2")[col].apply(lambda x: x.isna().sum()).to_dict())


print("\nStores with CompetitionOpenSinceYear < 2000:")
display(
    store.loc[
        store["CompetitionOpenSinceYear"] < 2000,
        ["Store", "StoreType", "CompetitionDistance", "CompetitionOpenSinceMonth", "CompetitionOpenSinceYear"]
    ].sort_values("CompetitionOpenSinceYear")
)


print("CompetitionDistance stats:")
print(store["CompetitionDistance"].describe().round(2))
print("Zero or negative distances:", (store["CompetitionDistance"] <= 0).sum())


train_clean = train.copy()
store_clean = store.copy()
test_clean = test.copy()


store_clean["has_competition_info"] = (
    store_clean["CompetitionOpenSinceMonth"].notna()
    & store_clean["CompetitionOpenSinceYear"].notna()
).astype("int8")
store_clean["has_promo2_info"] = (
    store_clean[["Promo2SinceWeek", "Promo2SinceYear", "PromoInterval"]]
    .notna()
    .all(axis=1)
).astype("int8")


store_clean.loc[
    (store_clean["Store"] == 815)
    & (store_clean["CompetitionOpenSinceYear"] == 1900),
    "CompetitionOpenSinceYear",
] = np.nan
store_clean.loc[store_clean["Store"] == 815, "has_competition_info"] = 0


train_clean["StateHoliday"] = train_clean["StateHoliday"].astype("string")
test_clean["StateHoliday"] = test_clean["StateHoliday"].astype("string")
print("Store 815 year:", store_clean.loc[store_clean["Store"] == 815, "CompetitionOpenSinceYear"].iloc[0])
print("Stores with unknown competition year:", store_clean["CompetitionOpenSinceYear"].isna().sum())


missing_open = test_clean[
    (test_clean["Store"] == 622) & test_clean["Open"].isna()
][["Store", "Date", "DayOfWeek"]]
print("Missing Open rows:", len(missing_open))
display(missing_open)


store_622 = train_clean[train_clean["Store"] == 622]
history = store_622.groupby("DayOfWeek")["Open"].agg(
    days="count", open_rate="mean", most_common=lambda x: x.mode().iloc[0]
).reset_index()
history["open_rate"] = (history["open_rate"] * 100).round(2)
display(history)


missing_open_review = missing_open.merge(history, on="DayOfWeek", how="left")
display(missing_open_review)


competition_median = store_clean["CompetitionDistance"].median()
store_clean["CompetitionDistance"] = store_clean["CompetitionDistance"].fillna(competition_median)
print("Median used:", competition_median)


comp_date_cols = ["CompetitionOpenSinceMonth", "CompetitionOpenSinceYear"]
store_clean[comp_date_cols] = store_clean[comp_date_cols].fillna(0)


promo_num_cols = ["Promo2SinceWeek", "Promo2SinceYear"]
store_clean[promo_num_cols] = store_clean[promo_num_cols].fillna(0)
store_clean["PromoInterval"] = store_clean["PromoInterval"].fillna("No Promo2")


test_clean.loc[
    (test_clean["Store"] == 622) & test_clean["Open"].isna(), "Open"
] = 1
print("Missing Open after fill:", test_clean["Open"].isna().sum())


print("Missing in store_clean:", store_clean.isna().sum().sum())
print("Missing in test_clean:", test_clean.isna().sum().sum())


train_merged = train_clean.merge(
    store_clean, on="Store", how="left", validate="many_to_one"
)
test_merged = test_clean.merge(
    store_clean, on="Store", how="left", validate="many_to_one"
)


print("Merged train:", train_merged.shape)
print("Merged test:", test_merged.shape)


PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
train_clean.to_csv(PROCESSED_DIR / "train_clean.csv", index=False)
store_clean.to_csv(PROCESSED_DIR / "store_clean.csv", index=False)
test_clean.to_csv(PROCESSED_DIR / "test_clean.csv", index=False)


train_merged.to_csv(PROCESSED_DIR / "train_merged.csv", index=False)
test_merged.to_csv(PROCESSED_DIR / "test_merged.csv", index=False)
print("Saved cleaned and merged files to:", PROCESSED_DIR)


for name in ["train_merged.csv", "store_clean.csv", "test_merged.csv"]:
    path = PROCESSED_DIR / name
    print(name, f"{path.stat().st_size / (1024**2):.1f} MB")


train_final = pd.read_csv(
    PROCESSED_DIR / "train_merged.csv", parse_dates=["Date"],
    dtype={"StateHoliday": "string"}
)
store_final = pd.read_csv(PROCESSED_DIR / "store_clean.csv")
test_final = pd.read_csv(
    PROCESSED_DIR / "test_merged.csv", parse_dates=["Date"],
    dtype={"StateHoliday": "string"}
)


assert len(train_final) == len(train)
assert len(store_final) == len(store)
assert len(test_final) == len(test)
assert train_final.isna().sum().sum() == 0
assert store_final.isna().sum().sum() == 0
assert test_final.isna().sum().sum() == 0


assert train_final.duplicated(["Store", "Date"]).sum() == 0
assert test_final.duplicated(["Store", "Date"]).sum() == 0
assert train_final["Store"].isin(store_final["Store"]).all()
assert test_final["Store"].isin(store_final["Store"]).all()


print("Final train:", train_final.shape)
print("Final stores:", store_final.shape)
print("Final test:", test_final.shape)
print("Customers in train/test:", "Customers" in train_final, "Customers" in test_final)
print("Test Open counts:")
print(test_final["Open"].value_counts(dropna=False).sort_index())
