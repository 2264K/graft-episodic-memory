"""
Figure 1 -- GRAFT write/read overview: injection pass (left) vs. query pass
(right), drawn as a schematic block diagram. Pure matplotlib (patches +
annotations), no external assets, no numeric results plotted (this is a
mechanism diagram, not a data figure).

Layout note: the memory store (slots + S) is drawn straddling the
write/read cut line deliberately -- it is the *only* element that
persists across the two structurally independent forward passes; no
hidden state or KV cache is shared otherwise.

CPU-only, run with:
  python scripts/fig1_overview.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "paper", "figs")
os.makedirs(OUT_DIR, exist_ok=True)

# Okabe-Ito colorblind-safe palette
C_LM = "#7F7F7F"
C_WRITE = "#0072B2"
C_READ = "#009E73"
C_GATE = "#D55E00"
C_MEM = "#333333"

plt.rcParams["font.family"] = "DejaVu Sans"


def box(ax, xy, w, h, text, fc, fontsize=9.0, textcolor="white",
        boxstyle="round,pad=0.02,rounding_size=0.05", lw=0, zorder=3):
    x, y = xy
    p = FancyBboxPatch((x, y), w, h, boxstyle=boxstyle, linewidth=lw,
                        facecolor=fc, edgecolor="none", zorder=zorder)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
             fontsize=fontsize, color=textcolor, zorder=zorder + 1)
    return (x + w / 2, y), (x + w / 2, y + h)


def varrow(ax, p0, p1, color="black", lw=1.6, connectionstyle="arc3,rad=0.0", mutation_scale=14, zorder=2, ls="-"):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=mutation_scale,
                         linewidth=lw, color=color, connectionstyle=connectionstyle,
                         zorder=zorder, shrinkA=2, shrinkB=2, linestyle=ls)
    ax.add_patch(a)


fig, ax = plt.subplots(figsize=(12.0, 7.2), dpi=300)
ax.set_xlim(0, 12)
ax.set_ylim(0, 7.2)
ax.axis("off")

# ---------------------------------------------------------------- headers
ax.text(2.9, 6.85, "Injection pass (write)", ha="center", va="center",
        fontsize=14, fontweight="bold", color=C_WRITE)
ax.text(9.1, 6.85, "Query pass (separate forward pass)", ha="center", va="center",
        fontsize=14, fontweight="bold", color=C_READ)

CUT_X = 6.0

# =================================================================
# LEFT: injection / write pass  (column x in [0.5, 5.3])
# =================================================================
lx, lw_box = 0.5, 4.8
lcx = lx + lw_box / 2  # 2.9

b1_bot, b1_top = box(ax, (lx, 6.15), lw_box, 0.5, "Frozen LM (no grad)", C_LM)

# surprisal inset with rising-edge gate
ins_x, ins_y, ins_w, ins_h = lx, 4.85, lw_box, 1.05
ax.add_patch(FancyBboxPatch((ins_x, ins_y), ins_w, ins_h, boxstyle="round,pad=0.02,rounding_size=0.04",
                             facecolor="#f2f2f2", edgecolor="#999999", linewidth=1.0, zorder=2))
t = np.linspace(0, 1, 60)
curve = 0.15 + 0.10 * np.sin(6 * t) ** 2
curve[20:24] = [0.18, 0.55, 0.80, 0.30]
curve[42:45] = [0.20, 0.62, 0.28]
xs = ins_x + 0.3 + t * (ins_w - 0.6)
ys = ins_y + 0.20 + curve * (ins_h - 0.55)
ax.plot(xs, ys, color=C_GATE, linewidth=1.4, zorder=3)
for idx in (22, 43):
    ax.plot([xs[idx]], [ys[idx]], marker="o", markersize=5, color=C_GATE, zorder=4)
    ax.plot([xs[idx], xs[idx]], [ins_y + 0.18, ys[idx]], color=C_GATE, linewidth=0.8,
             linestyle=":", zorder=3)
ax.text(ins_x + ins_w / 2, ins_y + ins_h - 0.16,
         r"surprisal $-\log p_{\mathrm{frozen}}(x_t\mid x_{<t})$", ha="center", va="center",
         fontsize=7.8, color="#333333")
ax.text(ins_x + ins_w / 2, ins_y - 0.20,
         "rising-edge gate (frozen) selects write anchors",
         ha="center", va="center", fontsize=8.2, color=C_GATE)
varrow(ax, b1_bot, (lcx, ins_y + ins_h))

# soft address selection
b3_bot, b3_top = box(ax, (lx, 3.55), lw_box, 0.6,
                      r"Soft address selection: softmax$_t(w\!\cdot\!\phi_t/\tau)$",
                      C_WRITE, fontsize=8.8)
varrow(ax, (lcx, ins_y - 0.34), b3_top)

# itemized append
b4_bot, b4_top = box(ax, (lx, 2.35), lw_box, 0.7,
                      "itemized append: (k, v) $\\to$ slots\n" + r"dense update: $S \leftarrow S + \delta k^{\top}$",
                      C_WRITE, fontsize=8.6)
varrow(ax, b3_bot, b4_top)

# write -> store: right-angle path (down, then right into the cylinder),
# kept clear of the chain-link annotation placed to its right
varrow(ax, (lcx, 2.35), (lcx, 1.00), color=C_WRITE, lw=1.5, mutation_scale=1)
ax.plot([lcx, 4.85], [1.00, 1.00], color=C_WRITE, linewidth=1.5, zorder=2)
varrow(ax, (4.55, 1.00), (4.85, 1.00), color=C_WRITE, lw=1.5, mutation_scale=13)

# small chain-link glyph + short label (full explanation moved to caption)
chain_gx, chain_gy = 3.55, 1.85
for i in range(3):
    cx = chain_gx + i * 0.32
    e = mpatches.Ellipse((cx, chain_gy), 0.30, 0.15, angle=20 if i % 2 == 0 else -20,
                          facecolor="none", edgecolor=C_GATE, linewidth=1.5, zorder=3)
    ax.add_patch(e)
ax.text(chain_gx + 0.32, chain_gy - 0.30,
        "chain links ($\\S$3.2)",
        ha="center", va="center", fontsize=7.8, color=C_GATE)

# =================================================================
# RIGHT: query / read pass  (column x in [6.7, 11.5])
# =================================================================
rx, rw_box = 6.7, 4.8
rcx = rx + rw_box / 2  # 9.1

r1_bot, r1_top = box(ax, (rx, 6.15), rw_box, 0.5, "Frozen LM (separate pass)", C_LM)

r2_bot, r2_top = box(ax, (rx, 5.00), rw_box, 0.65,
                      "Query addressing: learned query key\nfrom soft-selected hidden states",
                      C_READ, fontsize=8.8)
varrow(ax, r1_bot, r2_top)

r3_bot, r3_top = box(ax, (rx, 3.70), rw_box, 0.65,
                      r"Softmax competitive read: $a=\mathrm{softmax}(K_{\mathrm{slot}}k_q/\tau)$",
                      C_READ, fontsize=8.8)
varrow(ax, r2_bot, r3_top)

r4_bot, r4_top = box(ax, (rx, 2.40), rw_box, 0.65,
                      r"Mid-layer residual injection: $h(p)\leftarrow h(p)+\alpha\,r$",
                      C_GATE, fontsize=8.8)
varrow(ax, r3_bot, r4_top)

r5_bot, r5_top = box(ax, (rx, 1.20), rw_box, 0.55, "Generation (greedy)", C_LM)
varrow(ax, r4_bot, r5_top)

# loop arrow: generated token feeds back for the next chain hop
loop_x = rx + rw_box + 0.4
ax.plot([rx + rw_box, loop_x], [1.475, 1.475], color=C_READ, linewidth=1.5)
ax.plot([loop_x, loop_x], [1.475, 5.325], color=C_READ, linewidth=1.5)
varrow(ax, (loop_x, 5.325), (rx + rw_box, 5.325), color=C_READ, lw=1.5, mutation_scale=13)
ax.text(loop_x + 0.15, 3.4, "next hop: re-query\nwith prev. token's\nhidden state ($\\S$3.2)",
        ha="left", va="center", fontsize=8.0, color=C_READ)

# =================================================================
# CENTER: persistent memory store, straddling the cut line
# =================================================================
mem_cx, mem_cy = 5.7, 0.72
mem_w, mem_h = 1.6, 0.55
ax.add_patch(mpatches.Ellipse((mem_cx, mem_cy + mem_h / 2 - 0.04), mem_w, 0.22, facecolor=C_MEM, edgecolor="none", zorder=4))
ax.add_patch(mpatches.Rectangle((mem_cx - mem_w / 2, mem_cy - mem_h / 2 + 0.08), mem_w, mem_h - 0.16, facecolor=C_MEM, edgecolor="none", zorder=3))
ax.add_patch(mpatches.Ellipse((mem_cx, mem_cy - mem_h / 2 + 0.08), mem_w, 0.22, facecolor=C_MEM, edgecolor="none", zorder=3))
ax.text(mem_cx, mem_cy + 0.02, "slots\n$(K,V){+}S$", ha="center", va="center",
        fontsize=7.6, color="white", zorder=5, linespacing=1.1)
ax.text(mem_cx, mem_cy - mem_h / 2 - 0.20, "episode memory: the only state carried between the two passes",
        ha="center", va="center", fontsize=7.6, color=C_MEM)

# store -> read: right-angle path routed left of the right-hand column
# (x=6.55, between the cut line and the box edge at rx=6.7) so it never
# crosses the mid-layer-injection box, entering the softmax-read box
# from its left edge instead of its bottom.
read_entry_y = (r3_bot[1] + r3_top[1]) / 2
ax.plot([mem_cx + mem_w / 2 - 0.05, 6.62], [mem_cy + 0.10, mem_cy + 0.10], color=C_READ, linewidth=1.5, zorder=2)
ax.plot([6.62, 6.62], [mem_cy + 0.10, read_entry_y], color=C_READ, linewidth=1.5, zorder=2)
varrow(ax, (6.62, read_entry_y - 0.001), (rx, read_entry_y), color=C_READ, lw=1.5, mutation_scale=13)

# ---------------------------------------------------------------- cut line
# runs from just above the memory store up to just below the headers,
# with a gap left clear for the "no shared context" label
ax.plot([CUT_X, CUT_X], [1.55, 2.75], linestyle=(0, (6, 4)), color="black", linewidth=1.6, zorder=1)
ax.plot([CUT_X, CUT_X], [4.05, 6.55], linestyle=(0, (6, 4)), color="black", linewidth=1.6, zorder=1)
ax.text(CUT_X, 3.40, "no shared context or KV cache", ha="center", va="center",
        fontsize=8.6, style="italic", color="black", rotation=90,
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="black", lw=0.9), zorder=6)

fig.tight_layout()
png_path = os.path.join(OUT_DIR, "fig1_overview.png")
pdf_path = os.path.join(OUT_DIR, "fig1_overview.pdf")
fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.02)
print("wrote", png_path)
print("wrote", pdf_path)
