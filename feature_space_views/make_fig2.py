"""Figure 2: one validation radiograph, the reconstruction of each bank member, where each member's
standardised level-3 features differ from the base, and two region-mixed views."""
import sys
sys.path.insert(0, ".")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import config as C
from common import DEVICE, FeatureBank, bank_paths, cached_images, get_splits, load_sae, spatial_mix_views, seed_everything

OUT = __import__("os").environ.get("PAPER_DIR", "paper") + "/figures/F2_views.png"
seed_everything(3)
val_names = sorted(get_splits()["val_df"]["name"])
x = torch.from_numpy(cached_images([val_names[7]]).astype(np.float32) / 255).unsqueeze(1).to(DEVICE)

pairs = bank_paths("v2")
labels = {"base": "Base", "cosine": "Cosine", "ssim": "SSIM", "nmi": "NMI", "epi": "Edge"}
K = len(pairs)
fig, ax = plt.subplots(3, K, figsize=(2.2 * K, 6.9))
with torch.no_grad():
    for j, (n, p) in enumerate(pairs):
        rec = load_sae(p).eval()(x)[0]
        ax[0, j].imshow(rec[0, 0].cpu(), cmap="gray", vmin=0, vmax=1)
        ax[0, j].set_title(f"{labels[n]}: reconstruction", fontsize=9)
    bank = FeatureBank("v2")
    stat = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(
        torch.from_numpy(cached_images(val_names[:256]).astype(np.float32) / 255).unsqueeze(1),
        torch.zeros(256)), batch_size=64)
    bank.fit_stats(stat)
    Fk = bank.feats(x)                                   # [K,1,C,H,W], standardised
    for j in range(K):
        if j == 0:
            ax[1, 0].imshow(Fk[0][0].abs().mean(0).cpu(), cmap="viridis")
            ax[1, 0].set_title("base: mean |feature|", fontsize=9)
        else:
            ax[1, j].imshow((Fk[j][0] - Fk[0][0]).abs().mean(0).cpu(), cmap="magma")
            ax[1, j].set_title(f"|{labels[pairs[j][0]]} - base|", fontsize=9)
    vs = spatial_mix_views(bank, x, K, C.MIX_ALPHA, 4)
    for j, v in enumerate(vs[:K]):
        ax[2, j].imshow((v[0] - Fk[0][0]).abs().mean(0).cpu(), cmap="magma")
        ax[2, j].set_title(f"mixed view {j + 1}: |view - base|", fontsize=9)
for a in ax.ravel():
    a.axis("off")
fig.tight_layout()
fig.savefig(OUT, dpi=200, bbox_inches="tight")
print("saved", OUT)
