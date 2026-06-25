import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

METRICS_PATH = Path("reports/metrics.json")
FIGURES_DIR = Path("reports/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAMES = ["Regressão Linear", "Random Forest", "XGBoost"]
MODEL_KEYS = ["LinearRegression", "RandomForest", "XGBoost"]

COLORS = ["#93C5FD", "#3B82F6", "#1D4ED8"]
XGB_EDGE_COLOR = "#1E3A5F"

METRICS_FALLBACK = {
    "MAE":  [159.08, 152.04, 147.13],
    "RMSE": [244.31, 243.63, 232.96],
    "R2":   [0.2873, 0.2913, 0.3520],
    "MAPE": [57.58,  49.39,  50.20],
}

METRIC_LABELS = {
    "MAE":  "MAE (USD)",
    "RMSE": "RMSE (USD)",
    "R2":   "R²",
    "MAPE": "MAPE (%)",
}

METRIC_TITLES = {
    "MAE":  "Erro Médio Absoluto\n(menor é melhor)",
    "RMSE": "Erro Quadrático Médio\n(menor é melhor)",
    "R2":   "Coef. de Determinação\n(maior é melhor)",
    "MAPE": "Erro Percentual Médio\n(menor é melhor)",
}

FORMATS = {
    "MAE":  ".1f",
    "RMSE": ".1f",
    "R2":   ".4f",
    "MAPE": ".2f",
}

if METRICS_PATH.exists():
    with open(METRICS_PATH, encoding="utf-8") as f:
        raw = json.load(f)
    model_map = {m["model"]: m for m in raw["models"]}
    metrics = {}
    for k in METRICS_FALLBACK:
        metrics[k] = []
        for mk in MODEL_KEYS:
            val = model_map[mk][k]
            if k == "R2":
                metrics[k].append(val)
            elif k == "MAPE":
                metrics[k].append(val)
            else:
                metrics[k].append(val)
else:
    metrics = METRICS_FALLBACK

METRIC_KEYS = ["MAE", "RMSE", "R2", "MAPE"]

fig, axes = plt.subplots(1, 4, figsize=(16, 5))

x = np.arange(len(MODEL_NAMES))
bar_width = 0.5

for ax, mk in zip(axes, METRIC_KEYS):
    vals = metrics[mk]
    bars = ax.bar(
        x, vals, bar_width,
        color=COLORS,
        edgecolor=["none", "none", XGB_EDGE_COLOR],
        linewidth=[0, 0, 2],
        zorder=3,
    )

    for bar, v in zip(bars, vals):
        fmt = FORMATS[mk]
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{v:{fmt}}",
            ha="center", va="bottom", fontsize=9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_NAMES, fontsize=9, rotation=15)
    ax.set_ylabel(METRIC_LABELS[mk], fontsize=10)
    ax.set_title(METRIC_TITLES[mk], fontsize=10)
    ax.tick_params(axis="y", labelsize=9)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)

    for tick in ax.get_xticklabels():
        if tick.get_text() == "XGBoost":
            tick.set_fontweight("bold")

legend_handles = [
    plt.Rectangle((0, 0), 1, 1, facecolor=COLORS[2], edgecolor=XGB_EDGE_COLOR,
                  linewidth=2, label="XGBoost — modelo selecionado"),
]
fig.legend(
    handles=legend_handles,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.08),
    ncol=1,
    fontsize=10,
    frameon=False,
)

plt.tight_layout()

png_path = FIGURES_DIR / "leaderboard_modelos.png"
svg_path = FIGURES_DIR / "leaderboard_modelos.svg"

fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(svg_path, bbox_inches="tight", facecolor="white")

plt.close(fig)

print(f"PNG: {png_path.resolve()}")
print(f"SVG: {svg_path.resolve()}")
print()
print("Suggested caption:")
print("  Figura 8: Comparação de desempenho dos modelos avaliados — MAE, RMSE, R² e MAPE")
print("  Fonte: elaborado pelo autor (2026)")
