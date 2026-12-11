"""Exploratory Data Analysis for the Rossmann Store Sales project.

Run from any folder with: python code/03_exploratory_data_analysis.py
"""
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import TRAIN_MERGED as DATA_FILE, FIGURES_DIR
from src.helpers import display, save_plot


df = pd.read_csv(
    DATA_FILE, parse_dates=["Date"],
    dtype={"StateHoliday": "string"}, low_memory=False
)


print("Rows and columns:", df.shape)
print("Dates:", df["Date"].min().date(), "to", df["Date"].max().date())
print("Stores:", df["Store"].nunique())


display(df.dtypes.astype(str).rename("type").to_frame())
display(df.describe().T.round(1))


for col in ["Open", "Promo", "StateHoliday", "SchoolHoliday"]:
    print(col)
    display(df[col].value_counts(dropna=False).sort_index().to_frame("rows"))


possible_rows = df["Store"].nunique() * df["Date"].nunique()
print("Missing values:", df.isna().sum().sum())
print("Duplicate Store-Date rows:", df.duplicated(["Store", "Date"]).sum())
print("Absent store-days:", possible_rows - len(df))


by_open = df.groupby("Open")["Sales"].agg(
    rows="size", mean="mean", median="median", min="min", max="max",
    zero_sales=lambda values: values.eq(0).sum(),
)
display(by_open.round(1))


opened = df[df["Open"] == 1]
print("Open-day sales skew:", round(opened["Sales"].skew(), 2))
sns.histplot(data=opened, x="Sales", bins=50)
plt.title("Sales on open days")
plt.tight_layout()
save_plot(plt, FIGURES_DIR)


display(opened.nlargest(5, "Sales")[["Store", "Date", "Sales", "Promo"]])


opened["Month"] = opened["Date"].dt.month
opened["Day"] = opened["Date"].dt.day
opened["Year"] = opened["Date"].dt.year
opened["YearMonth"] = opened["Date"].dt.to_period("M").astype(str)


store_days = df.groupby("Store")["Date"].nunique()
full_stores = store_days[store_days == df["Date"].nunique()].index
complete_opened = opened[opened["Store"].isin(full_stores)]
by_month = complete_opened.groupby("Month")["Sales"].agg(["count", "mean", "median"])
display(by_month.round(1))


by_month["mean"].plot(marker="o", title="Mean open-day sales by month")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.xticks(range(1, 13))
plt.tight_layout()
save_plot(plt, FIGURES_DIR)


by_day = opened.groupby("Day")["Sales"].mean()
by_day.plot(marker="o", title="Mean sales by day of month", figsize=(8, 3))
plt.tight_layout()
save_plot(plt, FIGURES_DIR)


weekday_check = df[["Date", "DayOfWeek"]]
weekday_check["date_weekday"] = weekday_check["Date"].dt.dayofweek + 1
print("Day mapping matches:",
      (weekday_check["DayOfWeek"] == weekday_check["date_weekday"]).mean())


weekday = opened.groupby("DayOfWeek")["Sales"].agg(["count", "mean", "median"])
weekday["open_rate"] = df.groupby("DayOfWeek")["Open"].mean()
display(weekday.round(2))


weekday["mean"].plot(kind="bar", title="Mean sales by weekday")
plt.xlabel("DayOfWeek (1=Monday, 7=Sunday)")
plt.ylabel("Sales")
plt.tight_layout()
save_plot(plt, FIGURES_DIR)


sunday = df[df["DayOfWeek"] == 7].groupby("Store").agg(
    open_rate=("Open", "mean"), StoreType=("StoreType", "first")
)
display(sunday.groupby("StoreType")["open_rate"].agg(["count", "mean"]).round(3))
print("Overall Sunday open rate:", round(df.loc[df["DayOfWeek"] == 7, "Open"].mean(), 3))


monthly = opened.groupby("YearMonth").agg(
    mean_sales=("Sales", "mean"), stores=("Store", "nunique")
)
fixed_monthly = opened[opened["Store"].isin(full_stores)].groupby("YearMonth")["Sales"].mean()


monthly["mean_sales"].plot(label="All stores", figsize=(11, 4))
fixed_monthly.plot(label=f"{len(full_stores)} complete stores")
plt.title("Monthly mean sales on open days")
plt.xticks(rotation=60)
plt.legend()
plt.tight_layout()
save_plot(plt, FIGURES_DIR)


monthly["stores"].plot(title="Stores recorded each month", figsize=(10, 3))
plt.xticks(rotation=60)
plt.tight_layout()
save_plot(plt, FIGURES_DIR)
print("Complete-coverage stores:", len(full_stores))
print("2015 ends:", df.loc[df["Date"].dt.year == 2015, "Date"].max().date())


for col in ["StoreType", "Assortment"]:
    summary = opened.groupby(col)["Sales"].agg(["count", "mean", "median"])
    summary["stores"] = df.drop_duplicates("Store").groupby(col)["Store"].nunique()
    print(col)
    display(summary.round(1))


store_sales = opened.groupby("Store")["Sales"].agg(
    mean="mean", median="median", std="std", days="count"
)
store_sales["cv"] = store_sales["std"] / store_sales["mean"]
print("Top 10 stores:")
display(store_sales.nlargest(10, "mean").round(1))


print("Bottom 10 stores:")
display(store_sales.nsmallest(10, "mean").round(1))


store_info = df.drop_duplicates("Store").set_index("Store")
store_profile = store_info[["CompetitionDistance"]].join(
    store_sales["mean"].rename("mean_sales")
)
print("Distance and store mean sales (Spearman):",
      round(store_profile.corr(method="spearman").iloc[0, 1], 3))


sns.scatterplot(data=store_profile, x="CompetitionDistance", y="mean_sales", alpha=0.6)
plt.title("Competition distance and store mean sales")
plt.tight_layout()
save_plot(plt, FIGURES_DIR)


promo_summary = opened.groupby("Promo")["Sales"].agg(["count", "mean", "median"])
display(promo_summary.round(1))


sns.boxplot(data=opened, x="Promo", y="Sales", showfliers=False)
plt.title("Open-day sales by Promo")
plt.tight_layout()
save_plot(plt, FIGURES_DIR)


means = opened.groupby(["Store", "DayOfWeek", "Promo"])["Sales"].mean().unstack()
counts = opened.groupby(["Store", "DayOfWeek", "Promo"])["Sales"].size().unstack()
valid_groups = counts[(counts[0] >= 20) & (counts[1] >= 20)].index
difference = means.loc[valid_groups, 1] - means.loc[valid_groups, 0]


print("Store and weekday groups:", len(valid_groups))
print("Groups with higher mean during Promo (%):",
      round(difference.gt(0).mean() * 100, 1))
print("Median difference:", round(difference.median(), 1))


promo2_rows = opened[opened["Promo2"] == 1].copy()
promo2_rows["after_promo2_start"] = (
    (promo2_rows["Year"] > promo2_rows["Promo2SinceYear"])
    | ((promo2_rows["Year"] == promo2_rows["Promo2SinceYear"])
       & (promo2_rows["Date"].dt.isocalendar().week >= promo2_rows["Promo2SinceWeek"]))
)


month_names = {i: pd.Timestamp(2000, i, 1).strftime("%b") for i in range(1, 13)}
month_names[9] = "Sept"
promo2_rows["month_name"] = promo2_rows["Month"].map(month_names)
promo2_rows["listed_restart_month"] = promo2_rows.apply(
    lambda row: row["month_name"] in str(row["PromoInterval"]).split(","), axis=1
)


eligible = promo2_rows[promo2_rows["after_promo2_start"]]
within_store = eligible.groupby(["Store", "listed_restart_month"])["Sales"].mean().unstack()
within_store = within_store.dropna(subset=[False, True])
restart_difference = within_store[True] - within_store[False]


print("Stores compared:", len(restart_difference))
print("Mean in listed months:", round(within_store[True].mean(), 1))
print("Mean in other months:", round(within_store[False].mean(), 1))
print("Stores higher in listed months (%):",
      round(restart_difference.gt(0).mean() * 100, 1))


summary = pd.DataFrame({
    "listed restart months": within_store[True].agg(["count", "mean", "median"]),
    "other months": within_store[False].agg(["count", "mean", "median"]),
})
display(summary.round(1))


for col in ["StoreType", "Assortment", "Promo", "StateHoliday", "SchoolHoliday"]:
    print(col)
    display(opened.groupby(col)["Sales"].agg(["count", "mean", "median"]).round(1))


fig, axes = plt.subplots(2, 3, figsize=(15, 9))
plot_cols = ["StoreType", "Assortment", "Promo", "StateHoliday", "SchoolHoliday"]
for ax, col in zip(axes.flat, plot_cols):
    sns.boxplot(data=opened, x=col, y="Sales", showfliers=False, ax=ax)
    ax.set_title(f"Sales by {col}")
    ax.tick_params(axis="x", rotation=20)
axes.flat[-1].axis("off")
plt.tight_layout()
save_plot(plt, FIGURES_DIR)


print("Open rate by StateHoliday")
display(df.groupby("StateHoliday")["Open"].agg(["count", "mean"]).round(3))
print("Open rate by SchoolHoliday")
display(df.groupby("SchoolHoliday")["Open"].agg(["count", "mean"]).round(3))


print("Spearman correlation, Sales and Customers:",
      round(opened[["Sales", "Customers"]].corr(method="spearman").iloc[0, 1], 3))
customer_rows = opened[opened["Customers"] > 0]
sales_per_customer = customer_rows["Sales"] / customer_rows["Customers"]
print("Open rows with zero Customers:", opened["Customers"].eq(0).sum())
print("Median sales per customer:", round(sales_per_customer.median(), 2))
display(sales_per_customer.groupby(customer_rows["StoreType"]).median().round(2))


corr_cols = [
    "Sales", "Customers", "Promo", "Promo2", "DayOfWeek", "SchoolHoliday",
    "CompetitionDistance", "Year", "Month",
]
corr = opened[corr_cols].corr(method="spearman")
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0)
plt.title("Spearman correlation on open days")
plt.tight_layout()
save_plot(plt, FIGURES_DIR)
