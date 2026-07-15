"""
Figure 2 -- Content-based chaining for multi-token spans: entity key ->
token1 -> (token1's key-layer hidden re-queries memory) -> token2 -> ...
one hop at a time during generation.

The example span ("fried chicken and tomato soup") and query prefix
("...zqywqvo6326 had") are taken verbatim from the qualitative example
already reported in docs/paper/draft_experiments.md (Sec. 4.2) -- no new
numbers are introduced by this figure.

CPU-only, run with:
  python scripts/fig2_chain.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "paper", "figs")
os.makedirs(OUT_DIR, exist_ok=True)

C_QUERY = "#009E73"   # green -- query-side / entity anchor
C_HOP = "#D55E00"     # vermillion -- chain hops
C_MEM = "#333333"     # dark gray -- shared memory store
C_MUTED = "#555555"

plt.rcParams["font.family"] = "DejaVu Sans"


def box(ax, cx, cy, w, h, text, fc, ec, fontsize=9.2, textcolor="white", lw=1.6, zorder=3):
    p = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                        boxstyle="round,pad=0.02,rounding_size=0.06",
                        linewidth=lw, facecolor=fc, edgecolor=ec, zorder=zorder)
    ax.add_patch(p)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize,
             color=textcolor, zorder=zorder + 1)


fig, ax = plt.subplots(figsize=(11.5, 5.8), dpi=300)
ax.set_xlim(0, 11.5)
ax.set_ylim(0, 5.8)
ax.axis("off")

ax.text(5.75, 5.5, "Content-based chaining: each stored link is addressed by the previous token's hidden state",
        ha="center", va="center", fontsize=11.5, fontweight="bold", color="#1a1a1a")

# ---------------------------------------------------------------- boxes
tokens = ["fried", "chicken", "and", "tomato", "soup"]
n = len(tokens)
box_y = 3.65
box_h = 0.75
entity_w = 2.6
hop_w = 1.35

# span x range for hop tokens, evenly spaced after the entity box
x_entity = 1.55
hop_x0 = 3.75
hop_x_end = 10.7
hop_xs = [hop_x0 + i * (hop_x_end - hop_x0) / (n - 1) for i in range(n)]

box(ax, x_entity, box_y, entity_w, box_h,
    "entity anchor\n“…zqywqvo6326 had”", C_QUERY, "none", fontsize=9.4)

for i, (x, tok) in enumerate(zip(hop_xs, tokens)):
    box(ax, x, box_y, hop_w, box_h, f'"{tok}"\nhop {i}', C_HOP, "none", fontsize=9.4)

# ---------------------------------------------------------------- arrows between hops (the re-query loop)
def loop_arrow(ax, x0, x1, y, color, rad=-0.45, lw=1.8):
    a = FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=15,
                         linewidth=lw, color=color, connectionstyle=f"arc3,rad={rad}",
                         zorder=2, shrinkA=6, shrinkB=6)
    ax.add_patch(a)


# entity -> hop0: learned query addressing (distinct, from Figure 1's query pass)
loop_arrow(ax, x_entity + entity_w / 2, hop_xs[0] - hop_w / 2, box_y, C_QUERY, rad=-0.5)
ax.text((x_entity + entity_w / 2 + hop_xs[0] - hop_w / 2) / 2, box_y + 1.05,
        "learned query\naddressing\n(hop 0 only, $\\S$3.1)",
        ha="center", va="center", fontsize=7.8, color=C_QUERY)

# hop_i -> hop_{i+1}: content-addressed re-query via kappa(h_k(token_i))
for i in range(n - 1):
    x0 = hop_xs[i] + hop_w / 2
    x1 = hop_xs[i + 1] - hop_w / 2
    loop_arrow(ax, x0, x1, box_y, C_HOP, rad=-0.5)

ax.text((hop_xs[1] + hop_xs[2]) / 2, box_y + 1.15,
        r"re-query: $k_q(p)=\kappa(h_k(p))$ ($\S$3.2)",
        ha="center", va="center", fontsize=8.4, color=C_HOP)

# ---------------------------------------------------------------- shared memory bar
mem_y = 1.55
mem_h = 0.82
mem_x0, mem_x1 = 0.6, 11.0
ax.add_patch(FancyBboxPatch((mem_x0, mem_y - mem_h / 2), mem_x1 - mem_x0, mem_h,
                             boxstyle="round,pad=0.02,rounding_size=0.08",
                             facecolor=C_MEM, edgecolor="none", zorder=2))
ax.text((mem_x0 + mem_x1) / 2, mem_y + 0.13, r"shared slot buffer $(K_{\mathrm{slot}}, V_{\mathrm{slot}})$",
        ha="center", va="center", fontsize=9.4, color="white", zorder=3)
ax.text((mem_x0 + mem_x1) / 2, mem_y - 0.17, "softmax read each hop — no position index pointer",
        ha="center", va="center", fontsize=8.2, color="white", zorder=3)

# connectors from entity box and each hop box down into the shared store
for x in [x_entity] + hop_xs:
    ax.plot([x, x], [box_y - box_h / 2, mem_y + mem_h / 2 + 0.05], color="#999999",
            linewidth=1.0, linestyle=(0, (2, 2)), zorder=1)

# short write-key / read-key / independence labels (full explanation in caption)
ax.text(1.9, 0.55, r"write key: $\kappa(h_k(\mathrm{pos}-1))$",
        ha="center", va="center", fontsize=8.2, color=C_MUTED)
ax.text(5.75, 0.55, r"read key: $\kappa(h_k(\mathrm{token}))$",
        ha="center", va="center", fontsize=8.2, color=C_MUTED)
ax.text(9.6, 0.55, "independent passes,\nno shared KV cache",
        ha="center", va="center", fontsize=8.2, color=C_MUTED)

fig.tight_layout()
png_path = os.path.join(OUT_DIR, "fig2_chain.png")
pdf_path = os.path.join(OUT_DIR, "fig2_chain.pdf")
fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.02)
print("wrote", png_path)
print("wrote", pdf_path)
