"""Figure 1: pipeline schematic (vector PDF)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = __import__("os").environ.get("PAPER_DIR", "paper") + "/figures/F1_pipeline.pdf"
INK, MUTED = "#1f2933", "#52606d"
FILL = {"data": "#e4ecf7", "model": "#e8f3ea", "frozen": "#eeeeee", "view": "#fdf0e0", "test": "#f3e8f5"}

fig, ax = plt.subplots(figsize=(11, 5.6))
ax.set_xlim(0, 110); ax.set_ylim(0, 56); ax.axis("off")


def box(x, y, w, h, text, kind, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                fc=FILL[kind], ec=INK, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(x0, y0, x1, y1, text=None, dy=1.2):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11,
                                 lw=0.9, color=INK, shrinkA=0, shrinkB=0))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, text, ha="center", va="bottom", fontsize=7.2, color=MUTED)


def panel(x, y, label):
    ax.text(x, y, label, fontsize=10.5, fontweight="bold", color=INK, ha="left", va="top")


# (a) base autoencoder
panel(1, 55, "(a) Base autoencoder")
box(1, 42, 17, 8, "NIH ChestX-ray14\n99,341 images\n(held-out patients\nremoved)", "data")
arrow(18.5, 46, 24.5, 46)
box(25, 42, 20, 8, "Symmetric SAE\n4 encoder stages\nrecon. + feature MSE", "model")

# (b) branches
panel(50, 55, "(b) Members adapted on small data (stages 1-2 frozen)")
box(50, 42, 15, 8, "Curated train split\n4,763 images\n(no labels)", "data")
arrow(45.5, 46, 49.5, 46, "init")
for i, (n, c) in enumerate([("High-pass", 0), ("Low-pass", 1), ("CLAHE", 2), ("Masked", 3)]):
    box(69 + i * 10, 44, 9, 5, n, "model", fs=8)
arrow(65.5, 46.5, 68.5, 46.5)
ax.text(88.5, 41.6, "each member reconstructs its own target $t_k(x)$; only stages 3-4 + decoder train",
        ha="center", va="center", fontsize=7.6, color=INK)

# (c) view generation
panel(1, 35, "(c) Positive views during SSL pretraining")
box(1, 18, 13, 10, "Radiograph x\n(30,000 pool)", "data")
arrow(14.5, 23, 18.5, 23)
box(19, 16.5, 15, 13, "Safe image aug.\nrotation ±10°\ncrop 0.8–1.0\ngamma 0.9–1.1\nno flips", "view", fs=8)
arrow(34.5, 23, 38.5, 23)
box(39, 15, 17, 16, "Frozen bank\n(level-3 encoders)\nbase, high-pass,\nlow-pass, CLAHE,\nmasked\n→ 5 maps 128×16×16", "frozen", fs=8)
arrow(56.5, 23, 60.5, 23)
box(61, 16.5, 17, 13, "Region-level mixing\nDirichlet(α=0.5)\non a 4×4 grid,\nupsampled", "view", fs=8)
arrow(78.5, 23, 82.5, 23)
box(83, 18, 12, 10, "Feature crop\narea 0.4–1.0\n→ 16×16", "view", fs=8)
arrow(95.5, 23, 99, 23)
box(99.5, 16, 10, 14, "Backbone\n+ SSL loss\n(7 SSL\nmethods)", "model", fs=7.6)
ax.text(57, 13.2, "applied independently for each of the two views (DINO: 2 global + 4 local crops)",
        ha="center", va="center", fontsize=7.2, color=MUTED, style="italic")

# (d) test time
panel(1, 9.5, "(d) Evaluation (identical for every condition)")
box(1, 0.5, 13, 6, "Unaltered\nradiograph", "data", fs=8)
arrow(14.5, 3.5, 18.5, 3.5)
box(19, 0.5, 19, 6, "Frozen base encoder\n(level 3)", "frozen", fs=8)
arrow(38.5, 3.5, 42.5, 3.5)
box(43, 0.5, 19, 6, "Frozen SSL backbone\n512-d embedding", "test", fs=8)
arrow(62.5, 3.5, 66.5, 3.5)
box(67, 0.5, 26, 6, "Logistic-regression probe\n10 - 600 labels per class\n→ test AUROC", "test", fs=8)

fig.savefig(OUT, bbox_inches="tight")
fig.savefig(OUT.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
print("saved", OUT)
