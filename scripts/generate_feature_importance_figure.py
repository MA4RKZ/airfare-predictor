import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np

MODEL_PATH = Path("models/model.joblib")
FIGURES_DIR = Path("reports/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

pipeline = joblib.load(MODEL_PATH)
xgb = pipeline.named_steps["regressor"]
preprocessor = pipeline.named_steps["preprocessor"]

feature_names = preprocessor.get_feature_names_out()
importances = xgb.feature_importances_

indices = np.argsort(importances)[::-1][:15]
top_names = [feature_names[i] for i in indices]
top_importances = [importances[i] for i in indices]


def translate_feature(name):
    if name.startswith("Apt_1_"):
        val = name.replace("Apt_1_", "")
        val = val.replace("_infrequent_sklearn", "infrequente")
        return f"Aeroporto de origem ({val})"
    if name.startswith("Apt_2_"):
        val = name.replace("Apt_2_", "")
        val = val.replace("_infrequent_sklearn", "infrequente")
        return f"Aeroporto de destino ({val})"
    if name.startswith("CityMktID_1_"):
        val = name.replace("CityMktID_1_", "").replace(".0", "")
        val = val.replace("_infrequent_sklearn", "infrequente")
        return f"Mercado de origem ({val})"
    if name.startswith("CityMktID_2_"):
        val = name.replace("CityMktID_2_", "").replace(".0", "")
        val = val.replace("_infrequent_sklearn", "infrequente")
        return f"Mercado de destino ({val})"
    if name.startswith("MktCarrier_1_"):
        val = name.replace("MktCarrier_1_", "")
        val = val.replace("_infrequent_sklearn", "infrequente")
        return f"Companhia aérea ({val})"
    if name.startswith("PurWinGrp_"):
        val = name.replace("PurWinGrp_", "")
        val = val.replace("_infrequent_sklearn", "infrequente")
        return f"Janela de compra ({val})"
    if name == "RpMonth":
        return "Mês do relatório"
    if name == "SchFlMo_1":
        return "Mês do voo"
    if name == "CouponSeg":
        return "Segmentos do voo"
    return name


labels = [translate_feature(n) for n in top_names]
top_importances.reverse()
labels.reverse()

fig, ax = plt.subplots(figsize=(10, 7))
fig.patch.set_facecolor("white")

bars = ax.barh(labels, top_importances, color="#1D4ED8", zorder=3)

bars[-1].set_edgecolor("#1E3A5F")
bars[-1].set_linewidth(2)

for bar, val in zip(bars, top_importances):
    ax.text(
        bar.get_width(),
        bar.get_y() + bar.get_height() / 2,
        f"{val:.3f}",
        va="center",
        ha="left",
        fontsize=9,
    )

ax.set_xlabel("Importância (gain)", fontsize=11)
ax.tick_params(axis="y", labelsize=10)
ax.tick_params(axis="x", labelsize=10)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="x", linestyle="--", alpha=0.4, zorder=0)

plt.tight_layout()

png_path = FIGURES_DIR / "feature_importance.png"
svg_path = FIGURES_DIR / "feature_importance.svg"

fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(svg_path, bbox_inches="tight", facecolor="white")

plt.close(fig)

print(f"PNG: {png_path.resolve()}")
print(f"SVG: {svg_path.resolve()}")
print()
print("Suggested caption:")
print("  Figura 11: Importância das variáveis preditoras no modelo XGBoost")
print("  Fonte: elaborado pelo autor (2026)")
