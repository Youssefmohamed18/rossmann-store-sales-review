"""Small helpers shared by the command-line analysis files."""
from pathlib import Path
import pandas as pd

PLOT_FILES = [
    "Sales-on-open-days.png",
    "Mean-open-day-sales-by-month.png",
    "Mean-sales-by-day-of-month.png",
    "Mean-sales-by-weekday.png",
    "Monthly-mean-sales-on-open-days.png",
    "stores-recorded-each-month.png",
    "competition-distance-and-store-mean-sales.png",
    "open-day-sales-by-promo.png",
    "sales.png",
    "spearman-correlation-on-open-days.png",
]
_plot_number = 0

def display(value):
    """Print a readable table in the terminal."""
    if isinstance(value, pd.DataFrame):
        print(value.to_string(max_rows=60, max_cols=40))
    elif isinstance(value, pd.Series):
        print(value.to_string(max_rows=60))
    else:
        print(value)

def save_plot(plt, figures_dir: Path):
    """Save each EDA chart under its descriptive filename."""
    global _plot_number
    if _plot_number >= len(PLOT_FILES):
        raise ValueError("Add a filename to PLOT_FILES for this chart.")
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / PLOT_FILES[_plot_number]
    _plot_number += 1
    plt.gcf().tight_layout()
    plt.gcf().savefig(path, dpi=150, bbox_inches="tight")
    print(f"Chart saved: {path.relative_to(figures_dir.parent.parent)}")
    plt.close()
