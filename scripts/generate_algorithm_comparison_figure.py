import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

FIGURES_DIR = Path("reports/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

data = [
    ["Característica", "Regressão Linear", "Random Forest", "XGBoost"],
    ["Tipo de modelo", "Modelo estatístico linear", "Ensemble de árvores", "Boosting de árvores"],
    ["Relações capturadas", "Lineares", "Não lineares", "Não lineares complexas"],
    ["Número de modelos base", "1 modelo", "Várias árvores independentes", "Árvores sequenciais"],
    ["Interpretabilidade", "Alta", "Média", "Baixa a média"],
    ["Risco de overfitting", "Baixo", "Controlado por ensemble", "Controlado por regularização"],
    ["Uso no projeto", "Baseline", "Modelo comparativo", "Modelo selecionado"],
]

header = data[0]
rows = data[1:]

ncols = len(header)
nrows = len(rows) + 1

cell_text = []
for row in data:
    cell_text.append(row)

fig_width = 12
fig_height = 0.6 * nrows

fig, ax = plt.subplots(figsize=(fig_width, fig_height))
ax.axis("tight")
ax.axis("off")

table = ax.table(
    cellText=cell_text,
    loc="center",
    cellLoc="center",
)

col_widths = [0.22, 0.26, 0.26, 0.26]
for i, w in enumerate(col_widths):
    for r in range(nrows):
        table[(r, i)].set_width(w)

header_color = "#2c3e50"
header_text_color = "white"
even_row_color = "#f2f2f2"
odd_row_color = "white"
border_color = "#b0b0b0"

for r in range(nrows):
    for c in range(ncols):
        cell = table[(r, c)]
        cell.set_edgecolor(border_color)
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor(header_color)
            cell.get_text().set_color(header_text_color)
            cell.get_text().set_fontweight("bold")
            cell.get_text().set_fontsize(12)
        else:
            cell.get_text().set_fontsize(11)
            if r % 2 == 0:
                cell.set_facecolor(even_row_color)
            else:
                cell.set_facecolor(odd_row_color)

for r in range(1, nrows):
    cell = table[(r, 0)]
    cell.get_text().set_fontweight("bold")

for r in range(nrows):
    for c in range(ncols):
        cell = table[(r, c)]
        cell.PAD = 0.08

for r in range(nrows):
    table[(r, 0)].set_width(0.22)

table.auto_set_font_size(False)
table.set_fontsize(11)

fig.tight_layout(pad=0.3)

png_path = FIGURES_DIR / "figure_3_algorithm_comparison.png"
svg_path = FIGURES_DIR / "figure_3_algorithm_comparison.svg"

fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.1, facecolor="white")
fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.1, facecolor="white")

plt.close(fig)

print(f"PNG: {png_path.resolve()}")
print(f"SVG: {svg_path.resolve()}")
print("")
print("Suggested caption:")
print("  Figura 3: Comparação conceitual entre Regressão Linear, Random Forest e XGBoost")
print("  Fonte: elaborado pelo autor (2026).")
