"""Figures for the manuscript (written to $PAPER_DIR/figures, default ../../paper/figures).

F_views      one Shenzhen tuberculosis radiograph under every level and single operation, with the tracked lesion
             outline and the tracked position of the patient's right side ("R").
F_design     study design schematic.
F_knowledge  typicality of mirrored and badly exposed films: L0, L3 and L3 minus one operation (seed points).
F_expert     independent expert-model checks (heart side, lung field, read changes) with Wilson 95% intervals.
F_abstain    abstention AUROC of supervised classifiers versus augmentation level.
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import tv_tensors  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
RES = HERE / "outputs" / "results"
OUT = Path(os.environ.get("PAPER_DIR", HERE.parents[1] / "paper")) / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# validated categorical palette (slots 1-4) and inks
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans", "savefig.dpi": 300})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("saved", name)


# ------------------------------------------------------------------ F_views
def fig_views():
    from common import build_index, image_index
    from evaluate_clinical import lesion_masks
    from levels import level_transform
    N = 256
    les = lesion_masks()
    best, score = None, -1
    for n, m in les.items():                          # large, clearly one-sided Shenzhen lesion
        if not n.startswith("sz/"):
            continue
        m = np.asarray(m, bool); tot = m.sum()
        side = m[:, : m.shape[1] // 2].sum() / max(tot, 1)
        if side > 0.95 and 150 < tot < 900 and tot * side > score:
            best, score = n, tot * side
    with Image.open(image_index()[best]) as im:
        x = torch.from_numpy(np.asarray(im.convert("L").resize((N, N), Image.Resampling.BILINEAR),
                                        dtype=np.float32) / 255).unsqueeze(0)
    m = torch.from_numpy(np.asarray(les[best], np.uint8)).unsqueeze(0).float()
    m = torch.nn.functional.interpolate(m[None], size=(N, N), mode="nearest")[0].to(torch.uint8)
    mark = torch.zeros(1, N, N, dtype=torch.uint8); mark[0, 14:34, 14:34] = 1   # patient's right, upper corner
    # (title, condition, wanted draw): "lost" = an example draw that removes the lesion, "kept" = keeps it,
    # "flipped" = a mirrored draw; the draw is chosen to illustrate, rates are reported in the tables.
    panels = [("Clean (L0)", "L0", None), ("L1 light", "L1", "kept"), ("L2 moderate", "L2", "flipped"),
              ("L3 full: mirrored", "L3", "kept"), ("L3 full: lesion lost", "L3", "lost"),
              ("Flip", "flip", None), ("Jitter 0.8", "jit08", None), ("Crop, scale 0.2", "crop20", "lost"),
              ("Blur, $\\sigma\\leq2$", "blur2", None), ("Rotation $20^\\circ$", "rot20", None)]
    idmap = torch.arange(1, N * N + 1, dtype=torch.int32).reshape(1, N, N)
    lesion = m[0].flatten().bool()

    def draw(c, seed):
        torch.manual_seed(seed)
        if c == "L0":
            y, mm, mk, ids = x, m, mark, idmap
        else:
            y, mm, mk, ids = level_transform(c, N)(tv_tensors.Image(x), tv_tensors.Mask(m), tv_tensors.Mask(mark),
                                                   tv_tensors.Mask(idmap))
        ids = torch.as_tensor(ids)[0]
        seen = torch.unique(ids[ids > 0].long() - 1)                    # exact pixel tracking
        kept = 100 * float(lesion[seen].sum()) / float(lesion.sum())
        mk = torch.as_tensor(mk)[0].numpy() > 0
        flipped = mk.any() and np.argwhere(mk).mean(0)[1] > N / 2
        return y, mm, mk, kept, flipped

    fig, axes = plt.subplots(2, 5, figsize=(10, 4.9))
    for ax, (title, c, want) in zip(axes.flat, panels):
        for seed in range(500):
            y, mm, mk, kept, flipped = draw(c, seed)
            if want is None or (want == "lost" and kept < 5) or (want == "kept" and kept > 90 and not flipped) \
                    or (want == "flipped" and flipped and kept > 80):
                break
        y = torch.as_tensor(y)[0].clamp(0, 1).numpy()
        mm = torch.as_tensor(mm)[0].numpy() > 0
        ax.imshow(y, cmap="gray", vmin=0, vmax=1)
        if mm.any():
            ax.contour(mm, levels=[0.5], colors=[ORANGE], linewidths=1.2)
        if mk.any():
            yy, xx = np.argwhere(mk).mean(0)
            ax.text(xx, yy, "R", color=YELLOW, fontsize=10, fontweight="bold", ha="center", va="center")
        ax.set_title(title, fontsize=9, color=INK)
        ax.text(0.02, 0.02, f"lesion in view: {min(kept, 100):.0f}%", transform=ax.transAxes, fontsize=7,
                color="white", va="bottom", bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.55, lw=0))
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout(rect=(0.03, 0, 1, 1), h_pad=1.2)
    fig.text(0.008, 0.75, "Levels", fontsize=10, fontweight="bold", color=INK, rotation=90, va="center")
    fig.text(0.008, 0.27, "Single operations", fontsize=10, fontweight="bold", color=INK, rotation=90, va="center")
    save(fig, "F_views")
    return best


# ------------------------------------------------------------------ F_design
def fig_design():
    fig, ax = plt.subplots(figsize=(10, 3.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 36); ax.axis("off")

    def box(x, y, w, h, title, body, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=INK2, lw=0.8))
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=9, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h - 5.2, body, ha="center", va="top", fontsize=7.4, color=INK, linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1))
    box(0.5, 6, 17, 26, "Radiographs", "Indiana, Shenzhen\n(pretraining pool)\n\nMontgomery: external\nJSRT: nodules\nNIH: AP/PA check",
        "#eef4fc")
    box(22, 6, 18, 26, "Augmentation level", "L0  none\nL1  light, plausible\nL2  moderate\nL3  full natural-image\n\n"
        "+ L3 minus one operation\n(flip / jitter / crop / blur)", "#fdf0ea")
    box(44, 6, 18, 26, "Encoders", "SimCLR, MoCo v2, BYOL\n3 seeds each\n\nsupervised\nDenseNet-121 per level", "#eaf7f1")
    arrow(18.3, 19, 21.5, 19); arrow(40.8, 19, 44, 19)
    ys = [24.5, 14.5, 4.5]
    items = [("View audit", "Is the view still the same\nradiograph? (lesion, lungs, side)"),
             ("Knowledge audit", "What does the model now accept\nas a normal film? Does it warn?"),
             ("Accuracy", "Linear-probe AUROC on six tasks\nand an external hospital")]
    for y, (t, b) in zip(ys, items):
        box(66, y, 33, 8.2, t, b, "#fdf6e3")
        arrow(62.6, 19, 65.5, y + 4)
    ax.text(82.5, 0.3, "Independent expert models (TorchXRayVision) check the views", ha="center", fontsize=7.4,
            color=INK2, style="italic")
    save(fig, "F_design")


# ------------------------------------------------------------------ F_knowledge
def fig_knowledge():
    k = pd.concat([pd.read_csv(RES / f) for f in ("knowledge_ssl.csv", "knowledge_ssl_loo.csv",
                                                   "knowledge_ssl_loo2.csv") if (RES / f).exists()])
    k = k.drop_duplicates("model")
    k["cond"] = k.model.str.extract(r"^simclr_(.+)_L3_sae")[0]
    order = [("none", "L0\nnone"), ("standard", "L3\nfull"), ("standard-noflip", "L3\nno flip"),
             ("standard-nojit", "L3\nno jitter"), ("standard-nocrop", "L3\nno crop"), ("standard-noblur", "L3\nno blur")]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
    for ax, (col, ttl, colr) in zip(axes, [("K1_typ_flip", "Mirrored films", BLUE),
                                           ("K1_typ_exposure", "Non-diagnostic exposure", ORANGE)]):
        for i, (c, lab) in enumerate(order):
            v = k.loc[k.cond == c, col].values
            if len(v) == 0:
                continue
            ax.bar(i, v.mean(), width=0.62, color=colr, alpha=0.85 if c not in ("none",) else 0.45,
                   edgecolor="white", linewidth=2)
            ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=12, color=INK, zorder=3)
            ax.text(i, max(v.max(), v.mean()) + 0.02, f"{v.mean():.2f}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.axhline(0.5, color=INK2, lw=0.8, ls="--")
        ax.text(5.38, 0.503, "real\nfilm", fontsize=7, color=INK2, va="bottom", ha="left")
        ax.set_xticks(range(len(order))); ax.set_xticklabels([l for _, l in order], fontsize=8)
        ax.set_ylim(0.4, 1.05); ax.set_xlim(-0.5, 6.3); ax.set_title(ttl, fontsize=10, color=INK)
        ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    axes[0].set_ylabel("Typicality AUROC\n(1 = recognised as abnormal film)")
    fig.tight_layout()
    save(fig, "F_knowledge")


# ------------------------------------------------------------------ F_expert
def wilson(p, n, z=1.96):
    den = 1 + z ** 2 / n; c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


def fig_expert():
    e = pd.read_csv(RES / "expert_checks.csv").set_index("condition")
    n = int(e.n.iloc[0])
    conds = [("L1", "L1 light"), ("L2", "L2 moderate"), ("L3", "L3 full"), ("flip", "Flip"),
             ("crop20", "Crop 0.2"), ("jit08", "Jitter 0.8"), ("blur2", "Blur")]
    mets = [("wrong_side_pct", "Heart on the wrong side (%)", BLUE),
            ("incomplete_lungs_pct", "Lung field cut off (%)", AQUA),
            ("read_change_any_pct", "Expert read changes (%)", ORANGE)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    y = np.arange(len(conds))[::-1]
    for ax, (col, ttl, colr) in zip(axes, mets):
        p = np.array([e.loc[c, col] for c, _ in conds]) / 100
        lo, hi = wilson(p, n)
        ax.barh(y, 100 * p, height=0.6, color=colr, edgecolor="white", linewidth=2)
        ax.errorbar(100 * p, y, xerr=[100 * (p - lo), 100 * (hi - p)], fmt="none", ecolor=INK, lw=0.8, capsize=2)
        for yi, pi, hh in zip(y, p, hi):
            ax.text(100 * hh + 2, yi, f"{100 * pi:.0f}", va="center", fontsize=7.5, color=INK)
        ax.set_xlim(0, 110); ax.set_title(ttl, fontsize=9.5, color=INK)
        ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        base = e.loc["L0", col] if col == "wrong_side_pct" else 0
        ax.axvline(base, color=INK2, lw=0.8, ls="--")
    axes[0].set_yticks(y); axes[0].set_yticklabels([l for _, l in conds])
    fig.text(0.5, -0.02, f"n = {n} test films; error bars: Wilson 95% intervals; dashed: clean films",
             ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout()
    save(fig, "F_expert")


# ------------------------------------------------------------------ F_abstain
def fig_abstain():
    s = pd.read_csv(RES / "knowledge_consequences_sup.csv")
    s = s[~s.model.str.endswith("_s1")]
    s["lvl"] = s.model.map(lambda m: 1 if m.endswith("_L1") else 2 if m.endswith("_L2") else 3 if m.endswith("_L3") else 0)
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for task, lab, colr in [("iu_cardiomegaly", "Cardiomegaly", BLUE), ("sz_tb", "Tuberculosis", ORANGE)]:
        d = s[s.task == task].sort_values("lvl")
        ax.plot(d.lvl, d.K9_abstain_auroc, "-o", color=colr, lw=2, ms=8, mec="white", mew=1.5, label=lab)
        ax.text(3.12, d.K9_abstain_auroc.iloc[-1] + (0.012 if task == "iu_cardiomegaly" else -0.012), lab, color=INK, va="center", fontsize=8)
    ax.axhline(0.5, color=INK2, lw=0.8, ls="--")
    ax.text(0, 0.51, "no warning", fontsize=7, color=INK2, va="bottom")
    ax.set_xticks(range(4)); ax.set_xticklabels(["L0", "L1", "L2", "L3"])
    ax.set_xlim(-0.2, 3.9); ax.set_ylim(0.45, 0.95)
    ax.set_xlabel("Augmentation level used in training")
    ax.set_ylabel("Abstention AUROC\n(does low confidence flag degraded films?)")
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "F_abstain")


if __name__ == "__main__":
    which = sys.argv[1:] or ["views", "design", "knowledge", "expert", "abstain"]
    for w in which:
        r = globals()[f"fig_{w}"]()
        if r:
            print("example film:", r)
