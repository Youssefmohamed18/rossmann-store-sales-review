"""Data Understanding for the Rossmann Store Sales project.

Run from any folder with: python code/01_data_understanding.py
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import RAW_DIR as DATA_DIR
from src.helpers import display


train = pd.read_csv(DATA_DIR / "train.csv", low_memory=False, dtype={"StateHoliday": "string"})
store = pd.read_csv(DATA_DIR / "store.csv")
test = pd.read_csv(DATA_DIR / "test.csv", dtype={"StateHoliday": "string"})
sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")


datasets = {"train": train, "store": store, "test": test, "sample_submission": sample_sub}

for name, data in datasets.items():
    print(name, data.shape)


for name in ["train", "store", "test"]:
    print(name, list(datasets[name].columns))


for label, df in [("TRAIN", train), ("STORE", store), ("TEST", test)]:
    print(label)
    display(df.head())


def quick_report(df, name):
    print(f"{name}")
    report = pd.DataFrame({
        "dtype": df.dtypes,
        "missing": df.isna().sum(),
        "missing_%": (df.isna().mean() * 100).round(2),
        "unique_values": df.nunique(),
    })
    display(report)

for name, df in [("train", train), ("store", store), ("test", test)]: quick_report(df, name)


for col in ["StateHoliday", "SchoolHoliday", "Open", "Promo", "DayOfWeek"]:
    print(f"train: {col}")
    print(train[col].value_counts(dropna=False), "\n")

for col in ["StoreType", "Assortment", "Promo2", "PromoInterval"]:
    print(f"store: {col}")
    print(store[col].value_counts(dropna=False), "\n")

for col in ["StateHoliday", "Open"]:
    print(f"test: {col}")
    print(test[col].value_counts(dropna=False), "\n")


for col in ["Promo", "SchoolHoliday", "DayOfWeek", "StateHoliday"]:
    train_share = train[col].value_counts(normalize=True, dropna=False)
    test_share = test[col].value_counts(normalize=True, dropna=False)
    comparison = pd.concat([train_share, test_share], axis=1)
    comparison.columns = ["train", "test"]
    print(col)
    display((comparison.fillna(0) * 100).round(1))


train_stores = store[store["Store"].isin(train["Store"].unique())]
test_stores = store[store["Store"].isin(test["Store"].unique())]
print("Train stores:", train_stores["Store"].nunique())
print("Test stores:", test_stores["Store"].nunique())


for col in ["StoreType", "Assortment"]:
    train_share = train_stores[col].value_counts(normalize=True)
    test_share = test_stores[col].value_counts(normalize=True)
    comparison = pd.concat([train_share, test_share], axis=1)
    comparison.columns = ["train stores", "test stores"]
    print(col)
    display((comparison.fillna(0) * 100).round(1))


train["Date"] = pd.to_datetime(train["Date"])
test["Date"] = pd.to_datetime(test["Date"])

print("Train dates:", train["Date"].min().date(), "to", train["Date"].max().date())
print("Test dates:", test["Date"].min().date(), "to", test["Date"].max().date())
print("Days between train and test:",
      (test["Date"].min() - train["Date"].max()).days)


print("Stores in train:", train["Store"].nunique())
print("Stores in test:", test["Store"].nunique())
print("Stores in store.csv:", store["Store"].nunique())
print("Test stores not in train:", len(set(test["Store"]) - set(train["Store"])))


rows_per_store = train.groupby("Store").size()
print("Rows per store (min / max):", rows_per_store.min(), "/", rows_per_store.max())
print("Stores with fewer rows:", (rows_per_store < rows_per_store.max()).sum())


print("In train but NOT in test:", set(train.columns) - set(test.columns))
print("In test but NOT in train:", set(test.columns) - set(train.columns))


print("Sales summary by Open status (0 = closed, 1 = open):")
display(train.groupby("Open")["Sales"].describe())


print("Closed days with Sales > 0 :", ((train["Open"] == 0) & (train["Sales"] > 0)).sum())
print("Open days with Sales = 0  :", ((train["Open"] == 1) & (train["Sales"] == 0)).sum())
print("Rows with negative Sales   :", (train["Sales"] < 0).sum())


missing_open = test[test["Open"].isna()]
display(missing_open)


print("Stores involved:", sorted(missing_open["Store"].unique()))
print("Dates involved :", sorted(missing_open["Date"].dt.date.unique()))


zero_open = train[(train["Open"] == 1) & (train["Sales"] == 0)]
print("Rows:", len(zero_open))
print("Stores:", zero_open["Store"].nunique())
print("Date range:", zero_open["Date"].min().date(), "to", zero_open["Date"].max().date())
print("Customers equal to zero:", (zero_open["Customers"] == 0).sum())


print("Rows per store:")
print(zero_open["Store"].value_counts().head(10))
display(zero_open.sort_values("Date").head(10))


s622 = train[train["Store"] == 622]

print("Store 622 rows in train:", len(s622))
print("Open share by DayOfWeek (1 = Monday ... 7 = Sunday):")
print(s622.groupby("DayOfWeek")["Open"].mean().round(3))

print("\nStore 622 info:")
display(store[store["Store"] == 622])


s622_recent = s622.sort_values("Date")

print("Last 30 records for Store 622:")
display(
    s622_recent[
        ["Date", "DayOfWeek", "Sales", "Customers",
         "Open", "Promo", "StateHoliday", "SchoolHoliday"]
    ].tail(30)
)

print("\nOpen status by month:")
print(s622.groupby(s622["Date"].dt.to_period("M"))["Open"].mean().round(3))


promo_cols = ["Promo2SinceWeek", "Promo2SinceYear", "PromoInterval"]

print("Promo2 = 0 stores:", (store["Promo2"] == 0).sum())
print("  of those, all three promo columns missing:",
      ((store["Promo2"] == 0) & store[promo_cols].isna().all(axis=1)).sum())
print("Promo2 = 1 stores:", (store["Promo2"] == 1).sum())
print("  of those, any promo column missing:",
      ((store["Promo2"] == 1) & store[promo_cols].isna().any(axis=1)).sum())


print("Stores missing CompetitionDistance:")
display(store[store["CompetitionDistance"].isna()])
print("Missing distances:", store["CompetitionDistance"].isna().sum())


comp_cols = ["CompetitionOpenSinceMonth", "CompetitionOpenSinceYear"]
both_missing = store[comp_cols].isna().all(axis=1)
print("Month and year missing together:", both_missing.sum())
print("Missing dates with known distance:",
      (store[comp_cols].isna().any(axis=1) & store["CompetitionDistance"].notna()).sum())


print("CompetitionDistance summary:")
print(store["CompetitionDistance"].describe())
print("Competition year range:", store["CompetitionOpenSinceYear"].min(),
      "to", store["CompetitionOpenSinceYear"].max())


print("CompetitionOpenSinceYear value counts (sorted by year):")
print(store["CompetitionOpenSinceYear"].value_counts().sort_index())

early = store[store["CompetitionOpenSinceYear"] < 2000]
print("Stores with year < 2000:", len(early))
display(early[["Store", "StoreType", "CompetitionDistance",
               "CompetitionOpenSinceMonth", "CompetitionOpenSinceYear"]])


print("Store 815 full metadata:")
display(store[store["Store"] == 815])


print("CompetitionOpenSinceMonth unique values:")
print(sorted(store["CompetitionOpenSinceMonth"].dropna().unique()))

print("\nPromo2SinceWeek unique values:")
print(sorted(store["Promo2SinceWeek"].dropna().unique()))

print("\nPromo2SinceYear unique values:")
print(sorted(store["Promo2SinceYear"].dropna().unique()))


for name, df in [("train", train), ("store", store), ("test", test)]:
    print(f"{name} fully duplicated rows: {df.duplicated().sum()}")

key_dups = train.duplicated(subset=["Store", "Date"]).sum()
print("\ntrain duplicate (Store, Date) pairs:", key_dups)

if key_dups > 0:
    display(
        train[train.duplicated(subset=["Store", "Date"], keep=False)]
        .sort_values(["Store", "Date"])
        .head(10)
    )


# Verify left merge preserves train row count
merged_check = train.merge(store, on="Store", how="left", indicator=True)

print("Train rows:", len(train))
print("Merged rows:", len(merged_check))
print("Row count unchanged (expected 1,017,209):", len(merged_check) == len(train) == 1017209)
print("\n_merge value counts:")
print(merged_check["_merge"].value_counts())
print("\nTrain rows with no matching store:", (merged_check["_merge"] == "left_only").sum())
print("Rows in merged result:", merged_check.shape)
print("Duplicate (Store, Date) pairs after merge:",
      merged_check.duplicated(subset=["Store", "Date"]).sum())


print("Shape:", sample_sub.shape)
print("Columns:", list(sample_sub.columns))
print("Data types:")
print(sample_sub.dtypes)
display(sample_sub.head())


print("Sales summary:")
print(sample_sub["Sales"].describe())
print("Ids match test in order:", sample_sub["Id"].equals(test["Id"]))
print("Duplicate Ids:", sample_sub["Id"].duplicated().sum())
