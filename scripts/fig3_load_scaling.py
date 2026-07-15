"""
Figure 3 -- Memory-load scaling: GRAFT 32k (3-seed mean +/- std) vs. frozen
kNN references and the symbolic floor, across facts per episode.

Data source: docs/paper/draft_experiments.md, Table 3d (numbers copied
verbatim, not recomputed here -- no new measurement is taken by this
script).

CPU-only (matplotlib), run with:
  python scripts/fig3_load_scaling.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "paper", "figs")
os.makedirs(OUT_DIR, exist_ok=True)

# --- Table 3d, verbatim ---
n_facts = [4, 8, 16, 32]
graft_mean = [0.807, 0.752, 0.605, 0.378]
graft_std = [0.041, 0.054, 0.077, 0.058]
knn_gold = [0.925, 0.664, 0.435, 0.285]
knn_maxsurp = [0.807, 0.639, 0.436, 0.302]
symbolic = [0.232, 0.240, 0.242, 0.264]

# Okabe-Ito colorblind-safe categorical palette
C_GRAFT = "#0072B2"      # blue
C_KNN_GOLD = "#D55E00"   # vermillion
C_KNN_MAXSURP = "#E69F00"  # orange
C_SYMBOLIC = "#555555"   # neutral gray

x = np.arange(len(n_facts))

fig, ax = plt.subplots(figsize=(6.0, 4.2), dpi=300)

gm = np.array(graft_mean)
gs = np.array(graft_std)
ax.fill_between(x, gm - gs, gm + gs, color=C_GRAFT, alpha=0.18, linewidth=0)
ax.plot(x, gm, color=C_GRAFT, marker="o", markersize=7, linewidth=2.2,
        linestyle="-", label="GRAFT 32k", zorder=5)

ax.plot(x, knn_gold, color=C_KNN_GOLD, marker="s", markersize=6.5,
        linewidth=1.8, linestyle="--",
        label="kNN (gold query position)", zorder=4)

ax.plot(x, knn_maxsurp, color=C_KNN_MAXSURP, marker="^", markersize=7,
        linewidth=1.8, linestyle="-.",
        label="kNN (surprisal-max query)", zorder=4)

ax.plot(x, symbolic, color=C_SYMBOLIC, marker="D", markersize=5.5,
        linewidth=1.4, linestyle=":",
        label="Symbolic match (floor)", zorder=3)

ax.set_xticks(x)
ax.set_xticklabels([str(v) for v in n_facts])
ax.set_xlabel(r"Facts per episode ($n_{\mathrm{facts}}$)", fontsize=11)
ax.set_ylabel("Heldout full-span accuracy", fontsize=11)
ax.set_ylim(0.0, 1.0)
ax.grid(axis="y", color="0.85", linewidth=0.8, zorder=0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.legend(fontsize=8, loc="upper right", frameon=False, handlelength=2.6)

fig.tight_layout()
png_path = os.path.join(OUT_DIR, "fig3_load_scaling.png")
pdf_path = os.path.join(OUT_DIR, "fig3_load_scaling.pdf")
fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.02)
print("wrote", png_path)
print("wrote", pdf_path)
