"""
Analyses and figures for the paper.
  F2  example views                       figures/F2_views_<bank>.png
  F3  CKA heatmaps (v1clean vs v2 ...)    figures/F3_cka.png  + results/bank_cka.json
  --  reconstruction SSIM/PSNR per branch results/recon_metrics.csv
  F4  main AUROC bars                     figures/F4_auroc.png
  F5  label-efficiency curves (SimCLR)    figures/F5_label_efficiency.png
  F6  flip sensitivity                    figures/F6_flip.png + results/flip_sensitivity.csv
  F7  singular-value spectra              figures/F7_spectrum.png + results/effective_rank.csv
  F8  diversity vs AUROC                  figures/F8_div_vs_auroc.png
  --  DeLong (per seed) + Wilcoxon        results/delong.csv, results/wilcoxon.csv
All numbers are computed on the patient-disjoint validation split except AUROC/DeLong (test list).

Usage: python analysis.py [--banks v1clean v2] [--ref v2] [--seed-for-spectra 0]
"""
import argparse
import json
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import config as C
from common import (DEVICE, FeatureBank, bank_paths, cached_images, get_splits, load_sae,
                    psnr, ssim_map)
from evaluate import load_encoder
from stats import delong_test, wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument("--banks", nargs="+", default=["v1clean", "v2"])
ap.add_argument("--ref", default="v2", help="condition compared against all others")
ap.add_argument("--seed-for-spectra", type=int, default=0)
ap.add_argument("--n-images", type=int, default=512)
ap.add_argument("--run-filter", default="_e20_", help="only runs whose name contains this")
ap.add_argument("--skip-banks", action="store_true")
args = ap.parse_args()

val_names = sorted(get_splits()["val_df"]["name"])[:2048]
VAL = torch.from_numpy(np.array(cached_images(val_names), dtype=np.float32) / 255).unsqueeze(1)
N = args.n_images
FIG, RES = C.FIG_DIR, C.RESULTS_DIR


def batches(x, bs=64):
    for i in range(0, len(x), bs):
        yield x[i:i + bs].to(DEVICE)


# --------------------------------------------------------------- streaming linear CKA
class StreamCKA:
    """Exact linear CKA between K representations accumulated over batches."""
    def __init__(self, K, p):
        self.K, self.n = K, 0
        self.s = torch.zeros(K, p, dtype=torch.float64, device=DEVICE)
        self.g = torch.zeros(K, K, p, p, dtype=torch.float64, device=DEVICE)

    def add(self, Xs):                     # list of K tensors [n, p]
        Xs = [x.double() for x in Xs]
        self.n += Xs[0].shape[0]
        for a in range(self.K):
            self.s[a] += Xs[a].sum(0)
            for b in range(a, self.K):
                self.g[a, b] += Xs[a].t() @ Xs[b]

    def matrix(self):
        mu = self.s / self.n
        cov = {}
        for a in range(self.K):
            for b in range(a, self.K):
                cov[a, b] = self.g[a, b] / self.n - torch.outer(mu[a], mu[b])
        M = np.eye(self.K)
        for a in range(self.K):
            for b in range(a + 1, self.K):
                M[a, b] = M[b, a] = (cov[a, b].pow(2).sum() /
                                     (cov[a, a].pow(2).sum().sqrt() * cov[b, b].pow(2).sum().sqrt())).item()
        return M


@torch.no_grad()
def bank_analysis(tag):
    paths = bank_paths(tag)
    if not all(p.exists() for _, p in paths):
        print(f"skip bank {tag}: missing checkpoints"); return None
    models = [load_sae(p) for _, p in paths]
    names = [n for n, _ in paths]
    K, L = len(models), C.FEATURE_LEVEL - 1
    spatial, pooled = StreamCKA(K, 128), StreamCKA(K, 128)
    rec_rows = {n: {"ssim": [], "psnr": []} for n in names}
    for x in batches(VAL[:N]):
        outs = [m(x) for m in models]
        spatial.add([o[1][L].permute(0, 2, 3, 1).reshape(-1, 128) for o in outs])
        pooled.add([F.adaptive_avg_pool2d(o[1][L], 1).flatten(1) for o in outs])
        for n, o in zip(names, outs):
            rec_rows[n]["ssim"].append(ssim_map(x, o[0]).mean((1, 2, 3)).cpu())
            rec_rows[n]["psnr"].append(psnr(x, o[0]).cpu())
    Ms, Mp = spatial.matrix(), pooled.matrix()
    off = ~np.eye(K, dtype=bool)
    rec = [{"bank": tag, "member": n, "ssim": torch.cat(v["ssim"]).mean().item(),
            "ssim_sd": torch.cat(v["ssim"]).std().item(),
            "psnr": torch.cat(v["psnr"]).mean().item()} for n, v in rec_rows.items()]
    return {"names": names, "cka_spatial": Ms.tolist(), "cka_pooled": Mp.tolist(),
            "mean_offdiag_spatial": float(Ms[off].mean()),
            "mean_offdiag_pooled": float(Mp[off].mean()), "recon": rec}


# --------------------------------------------------------------- F3 + recon table + F2
bank_res = {}
for tag in ([] if args.skip_banks else sorted(set(args.banks) | {p.name for p in C.BANKS_DIR.iterdir() if p.is_dir()})):
    r = bank_analysis(tag)
    if r:
        bank_res[tag] = r
if bank_res: json.dump({k: {kk: vv for kk, vv in v.items() if kk != "recon"} for k, v in bank_res.items()},
          open(RES / "bank_cka.json", "w"), indent=2)
if bank_res: pd.DataFrame([row for v in bank_res.values() for row in v["recon"]]).to_csv(
    RES / "recon_metrics.csv", index=False)

show = [b for b in args.banks if b in bank_res]
if show:
    fig, axes = plt.subplots(1, len(show), figsize=(5 * len(show), 4.4), squeeze=False)
    for ax, tag in zip(axes[0], show):
        M = np.array(bank_res[tag]["cka_spatial"]); nm = bank_res[tag]["names"]
        im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis")
        ax.set_xticks(range(len(nm)), nm, rotation=35); ax.set_yticks(range(len(nm)), nm)
        for i, j in product(range(len(nm)), repeat=2):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                    color="white" if M[i, j] < 0.6 else "black", fontsize=8)
        ax.set_title(f"{tag}: linear CKA (level {C.FEATURE_LEVEL})")
    fig.colorbar(im, ax=axes[0].tolist(), fraction=0.03)
    fig.savefig(FIG / "F3_cka.png", dpi=200, bbox_inches="tight"); plt.close(fig)

for tag in show:   # F2: reconstructions + level-3 channel-mean maps + |F_k - F_base|
    with torch.no_grad():
        models = [load_sae(p) for _, p in bank_paths(tag)]
        x = VAL[:1].to(DEVICE)
        outs = [m(x) for m in models]
    nm = bank_res[tag]["names"]
    fig, ax = plt.subplots(3, len(nm) + 1, figsize=(2.4 * (len(nm) + 1), 7.2))
    ax[0, 0].imshow(x[0, 0].cpu(), cmap="gray"); ax[0, 0].set_title("input (unaltered)")
    fb = outs[0][1][C.FEATURE_LEVEL - 1][0]
    for k, (n, o) in enumerate(zip(nm, outs), 1):
        fk = o[1][C.FEATURE_LEVEL - 1][0]
        ax[0, k].imshow(o[0][0, 0].cpu(), cmap="gray", vmin=0, vmax=1); ax[0, k].set_title(f"{n} recon")
        ax[1, k].imshow(fk.mean(0).cpu(), cmap="magma"); ax[1, k].set_title("feature mean")
        ax[2, k].imshow((fk - fb).abs().mean(0).cpu(), cmap="magma"); ax[2, k].set_title("|F_k - F_base|")
    for a in ax.ravel():
        a.axis("off")
    fig.savefig(FIG / f"F2_views_{tag}.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# --------------------------------------------------------------- AUROC tables, F4, F5
auc_path = RES / "auroc.csv"
if auc_path.exists():
    df = pd.read_csv(auc_path).drop_duplicates(subset=["run", "task", "budget"], keep="last")
    df = df[~df["run"].str.contains("_stem-") & df["run"].str.contains(args.run_filter, regex=False)]
    summ = df.groupby(["task", "method", "condition", "level", "stem", "budget"])["auroc"] \
             .agg(["mean", "std", "count"]).reset_index()
    summ.to_csv(RES / "auroc_summary.csv", index=False)

    main = summ[(summ.level == C.FEATURE_LEVEL) & (summ.stem == "sae")]
    for task in main.task.unique():
        bmax = max(C.LABEL_BUDGETS)
        t = main[(main.task == task) & (main.budget == bmax)]
        piv = t.pivot(index="method", columns="condition", values="mean")
        err = t.pivot(index="method", columns="condition", values="std")
        ax = piv.plot.bar(yerr=err, figsize=(10, 4.5), capsize=2, rot=0)
        ax.set_ylabel("AUROC"); ax.set_title(f"{task}: {bmax} labels/class (mean ± sd over seeds)")
        lo = np.nanmin(piv.values) - 0.05
        ax.set_ylim(max(0.5, lo), 1.0); ax.legend(fontsize=8, ncol=3)
        plt.savefig(FIG / f"F4_auroc_{task}.png", dpi=200, bbox_inches="tight"); plt.close()

        s = main[(main.task == task) & (main.method == "simclr")]
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for cond, g in s.groupby("condition"):
            g = g.sort_values("budget")
            ax.errorbar(g.budget, g["mean"], yerr=g["std"], marker="o", capsize=3, label=cond)
        ax.set_xscale("log"); ax.set_xlabel("labelled images per class"); ax.set_ylabel("AUROC")
        ax.set_title(f"SimCLR label efficiency ({task})"); ax.legend(fontsize=8)
        fig.savefig(FIG / f"F5_label_efficiency_{task}.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # DeLong (per seed) and Wilcoxon (paired over method x seed) vs reference condition
    dl_rows, wx_rows = [], []
    ref = df[(df.condition == args.ref) & (df.stem == "sae")]
    for _, r in ref.iterrows():
        others = df[(df.task == r.task) & (df.method == r.method) & (df.seed == r.seed) &
                    (df.budget == r.budget) & (df.condition != r.condition)]
        a = np.load(RES / f"pred_{r.run}_{r.task}_b{r.budget}.npz")
        for _, o in others.iterrows():
            b = np.load(RES / f"pred_{o.run}_{o.task}_b{o.budget}.npz")
            assert np.array_equal(a["y"], b["y"])
            au1, au2, pv = delong_test(a["y"], a["p"], b["p"])
            dl_rows.append({"task": r.task, "method": r.method, "seed": r.seed, "budget": r.budget,
                            "ref": args.ref, "other": o.condition, "other_stem": o.stem,
                            "auc_ref": au1, "auc_other": au2, "p_delong": pv})
    dl = pd.DataFrame(dl_rows)
    dl.to_csv(RES / "delong.csv", index=False)
    if len(dl):
        for (task, budget, other, ostem), g in dl.groupby(["task", "budget", "other", "other_stem"]):
            st, pv = wilcoxon(g.auc_ref, g.auc_other) if len(g) >= 2 else (np.nan, np.nan)
            wx_rows.append({"task": task, "budget": budget, "ref": args.ref, "other": other,
                            "other_stem": ostem, "n_pairs": len(g),
                            "mean_diff": float((g.auc_ref - g.auc_other).mean()),
                            "wilcoxon_stat": st, "p": pv})
        pd.DataFrame(wx_rows).to_csv(RES / "wilcoxon.csv", index=False)

    # F8: diversity (mean off-diagonal CKA) vs AUROC for bank conditions, SimCLR, max budget
    pts = []
    for tag, r in bank_res.items():
        g = main[(main.condition == tag) & (main.method == "simclr") & (main.budget == max(C.LABEL_BUDGETS))]
        if len(g):
            pts.append((tag, r["mean_offdiag_spatial"], g["mean"].mean(), g["std"].mean()))
    if pts:
        fig, ax = plt.subplots(figsize=(5, 4))
        for tag, x_, y_, e_ in pts:
            ax.errorbar(x_, y_, yerr=e_, fmt="o", capsize=3); ax.annotate(tag, (x_, y_), fontsize=8)
        ax.set_xlabel("mean inter-member linear CKA (lower = more diverse)"); ax.set_ylabel("AUROC (SimCLR)")
        fig.savefig(FIG / "F8_div_vs_auroc.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# --------------------------------------------------------------- F6 flip sensitivity, F7 spectra
flip_rows, rank_rows = [], []
fig7, ax7 = plt.subplots(figsize=(6, 4))
for ck_path in sorted(C.SSL_DIR.glob("*.pt")):
    run = ck_path.stem
    if args.run_filter not in run:
        continue
    try:
        ck, bb, bank = load_encoder(run)
    except Exception as e:   # noqa
        print("skip", run, e); continue
    embs, flips = [], []
    with torch.no_grad():
        for x in batches(VAL[:N]):
            f = lambda im: bb(bank.stem(im, "base") if bank is not None else im)   # noqa: E731
            e, ef = f(x), f(torch.flip(x, dims=[3]))
            embs.append(e.cpu()); flips.append(F.cosine_similarity(e, ef, dim=1).cpu())
        for x in batches(VAL[N:2048]):
            embs.append(bb(bank.stem(x, "base") if bank is not None else x).cpu())
    cs = torch.cat(flips)
    flip_rows.append({"run": run, "method": ck["method"], "condition": ck["condition"],
                      "stem": ck["stem"], "seed": ck["args"]["seed"],
                      "flip_cos_mean": cs.mean().item(), "flip_cos_sd": cs.std().item()})
    E = torch.cat(embs).double(); E = E - E.mean(0)
    sv = torch.linalg.svdvals(E); pnorm = sv / sv.sum()
    erank = float(torch.exp(-(pnorm * torch.log(pnorm.clamp_min(1e-12))).sum()))
    rank_rows.append({"run": run, "method": ck["method"], "condition": ck["condition"],
                      "stem": ck["stem"], "seed": ck["args"]["seed"], "effective_rank": erank})
    if ck["method"] == "simclr" and ck["args"]["seed"] == args.seed_for_spectra and ck["stem"] == "sae":
        ax7.plot(torch.log(sv / sv[0]).numpy(), label=ck["condition"])
ax7.set_xlabel("singular value index"); ax7.set_ylabel("log normalised singular value")
ax7.set_title("Embedding spectrum (SimCLR)"); ax7.legend(fontsize=8)
fig7.savefig(FIG / "F7_spectrum.png", dpi=200, bbox_inches="tight"); plt.close(fig7)
pd.DataFrame(rank_rows).to_csv(RES / "effective_rank.csv", index=False)

if flip_rows:
    fl = pd.DataFrame(flip_rows); fl.to_csv(RES / "flip_sensitivity.csv", index=False)
    g = fl[fl.stem == "sae"].groupby(["method", "condition"])["flip_cos_mean"].agg(["mean", "std"]).reset_index()
    piv = g.pivot(index="method", columns="condition", values="mean")
    ax = piv.plot.bar(yerr=g.pivot(index="method", columns="condition", values="std"),
                      figsize=(10, 4), rot=0, capsize=2)
    ax.set_ylabel("cos(f(x), f(flip(x)))  (lower = more laterality-aware)")
    plt.savefig(FIG / "F6_flip.png", dpi=200, bbox_inches="tight"); plt.close()
print("Done. Figures ->", FIG, "| tables ->", RES)
