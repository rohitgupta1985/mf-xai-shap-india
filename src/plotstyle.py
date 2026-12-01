"""Shared figure style for all thesis notebooks (print-friendly, light background)."""
import matplotlib.pyplot as plt

CAT_COL = {"Equity": "#2a78d6", "Debt": "#eb6834", "Hybrid": "#1baf7a"}
MODEL_COL = {"Naive baseline": "#9a9893", "Random Forest": "#2a78d6", "XGBoost": "#eb6834",
             "LightGBM": "#1baf7a", "LSTM": "#eda100", "iTransformer": "#e87ba4",
             "iTransformer (cross-fund)": "#4a3aa7"}
MODEL_ORDER = ["Naive baseline", "Random Forest", "XGBoost", "LightGBM", "LSTM", "iTransformer"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"


def apply():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.family": "serif", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.edgecolor": "#8a8984", "axes.axisbelow": True,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "legend.frameon": False, "legend.fontsize": 8,
    })
