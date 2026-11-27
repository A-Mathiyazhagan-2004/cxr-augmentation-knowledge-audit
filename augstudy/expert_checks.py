"""Independent 'expert model' checks of augmented chest radiographs (TorchXRayVision; Cohen et al.).

None of these models was trained in this study. For each test film and each augmentation condition:
  heart side        PSPNet heart and spine masks; heart centroid relative to the spine (normal PA: heart to the
                    viewer's right). wrong_side = heart centroid on the viewer's left (dextrocardia appearance).
  CTR               cardiothoracic ratio = heart width / thoracic (lung-union) width from the masks;
                    |dCTR| vs the clean film and cardiomegaly-status change at CTR 0.5.
  field             exact pixel tracking: share of the clean film's lung field (and heart) still in view;
                    incomplete_lungs = <95% of the lung field visible (apices / costophrenic angles cut).
  typicality        kNN (k=10, cosine) distance of the expert classifier's features to OTHER clean films
                    (own original excluded; Sun et al. 2022); flagged = above the clean 95th percentile.
  realism           autoencoder (trained on real radiographs only) reconstruction error;
                    flagged = error above the 95th percentile of clean films; AUROC clean vs augmented.
  expert read       DenseNet-121 'all' (8 public datasets): share of films whose call changes (operating point 0.5)
                    for Cardiomegaly, Effusion, Consolidation, Nodule, Mass, Pneumothorax, Atelectasis, Edema.
Usage: python expert_checks.py [--n-per-ds 100] [--conds ...]
"""
import argparse
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from torchvision import tv_tensors

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]) if __import__("pathlib").Path(__file__).parent.name == "analysis" else str(__import__("pathlib").Path(__file__).resolve().parent))
import config as C  # noqa: E402
from common import build_index, image_index  # noqa: E402
from levels import OPS, level_transform  # noqa: E402

import torchxrayvision as xrv  # noqa: E402

N = 512
DEV = "cuda" if torch.cuda.is_available() else "cpu"
PATH = ["Cardiomegaly", "Effusion", "Consolidation", "Nodule", "Mass", "Pneumothorax", "Atelectasis", "Edema"]


def load(path):
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((N, N), Image.Resampling.BILINEAR), dtype=np.float32) / 255
    return torch.from_numpy(a).unsqueeze(0)


def to_xrv(x):                               # [B,1,H,W] in [0,1] -> xrv range [-1024, 1024]
    return x * 2048 - 1024


@torch.no_grad()
def segment(seg, X, bs=8):
    out = []
    for i in range(0, len(X), bs):
        out.append((torch.sigmoid(seg(to_xrv(X[i:i + bs]).to(DEV))) > 0.5).cpu())
    return torch.cat(out)                     # [B,14,N,N] bool


def span(m, lo=2, hi=98):
    xs = torch.nonzero(m.any(0)).flatten().float()
    if len(xs) < 5:
        return np.nan, np.nan
    return float(torch.quantile(xs, lo / 100)), float(torch.quantile(xs, hi / 100))


def anatomy(masks, tg):
    H, Lr, Ll, Sp = (masks[tg.index(k)] for k in ("Heart", "Right Lung", "Left Lung", "Spine"))
    lungs = Lr | Ll
    h0, h1 = span(H); t0, t1 = span(lungs)
    ctr = (h1 - h0) / (t1 - t0) if np.isfinite([h0, h1, t0, t1]).all() and t1 > t0 else np.nan
    hx = torch.nonzero(H)[:, 1].float().mean().item() if H.any() else np.nan
    sx = torch.nonzero(Sp)[:, 1].float().mean().item() if Sp.any() else N / 2
    return {"ctr": ctr, "heart_offset": (hx - sx) / N if np.isfinite(hx) else np.nan,
            "heart_area": float(H.float().mean()), "lung_area": float(lungs.float().mean())}


@torch.no_grad()
def ae_err(ae, X, bs=16):
    out = []
    for i in range(0, len(X), bs):
        x = F.interpolate(X[i:i + bs], size=224, mode="bilinear", antialias=True).to(DEV)
        z = to_xrv(x)
        r = ae(z)["out"]
        out.append(((r - z) / 2048).pow(2).flatten(1).mean(1).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def classify(clf, X, bs=32):
    idx = [clf.pathologies.index(p) for p in PATH]
    out = []
    for i in range(0, len(X), bs):
        x = F.interpolate(X[i:i + bs], size=224, mode="bilinear", antialias=True).to(DEV)
        out.append(clf(to_xrv(x))[:, idx].float().cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def feats(clf, X, bs=32):
    out = []
    for i in range(0, len(X), bs):
        x = F.interpolate(X[i:i + bs], size=224, mode="bilinear", antialias=True).to(DEV)
        out.append(F.normalize(clf.features2(to_xrv(x)).float(), dim=1).cpu())
    return torch.cat(out)


def knn_loo(Fq, Fc, k=10):
    """k-th NN cosine distance of each query i to clean films excluding film i itself."""
    s = Fq @ Fc.t()
    s.fill_diagonal_(-2.0)
    return (1 - s.topk(k, dim=1).values[:, -1]).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-ds", type=int, default=100)
    ap.add_argument("--conds", nargs="*", default=["L1", "L2", "L3"] + OPS)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0)
    df = build_index()
    df = df[df.split == "test"]
    names = []
    for ds in ("iu", "sz", "mg", "js"):
        d = df[df.ds == ds]
        names += list(d.sample(min(a.n_per_ds, len(d)), random_state=0).name)
    paths = image_index()
    X0 = torch.stack([load(paths[n]) for n in names])
    print("films:", len(names), flush=True)

    seg = xrv.baseline_models.chestx_det.PSPNet().to(DEV).eval()
    ae = xrv.autoencoders.ResNetAE(weights="101-elastic").to(DEV).eval()
    clf = xrv.models.DenseNet(weights="densenet121-res224-all").to(DEV).eval()
    tg = list(seg.targets)

    M0 = segment(seg, X0)
    A0 = [anatomy(m, tg) for m in M0]
    lung0 = [(m[tg.index("Right Lung")] | m[tg.index("Left Lung")]) for m in M0]
    heart0 = [m[tg.index("Heart")] for m in M0]
    e0 = ae_err(ae, X0)
    p0 = classify(clf, X0)
    thr_e = np.quantile(e0, 0.95)
    F0 = feats(clf, X0)
    t0 = knn_loo(F0, F0)
    thr_t = np.quantile(t0, 0.95)
    idmap = torch.arange(1, N * N + 1, dtype=torch.int32).reshape(1, N, N)

    per, summ = [], []
    base = pd.DataFrame(A0); base["name"] = names
    summ.append({"condition": "L0", "n": len(names), "wrong_side_pct": 100 * float((base.heart_offset < 0).mean()),
                 "ctr_mean": float(base.ctr.mean()), "abs_dctr": 0.0, "cm_status_change_per1000": 0.0,
                 "lung_visible": 1.0, "incomplete_lungs_pct": 0.0, "heart_visible": 1.0,
                 "ae_flagged_pct": 100 * float((e0 > thr_e).mean()), "ae_auroc": 0.5,
                 "typ_flagged_pct": 100 * float((t0 > thr_t).mean()), "typ_auroc": 0.5,
                 **{f"read_change_{p}_pct": 0.0 for p in PATH}, "read_change_any_pct": 0.0})
    for c in a.conds:
        tf = level_transform(c, N)
        Xs, vis_l, vis_h = [], [], []
        for i in range(len(X0)):
            y, ids = tf(tv_tensors.Image(X0[i]), tv_tensors.Mask(idmap))
            Xs.append(torch.as_tensor(y).clamp(0, 1))
            v = torch.unique(ids[ids > 0].long() - 1)
            seen = torch.zeros(N * N, dtype=torch.bool); seen[v] = True; seen = seen.reshape(N, N)
            vis_l.append(float((seen & lung0[i]).sum() / max(int(lung0[i].sum()), 1)))
            vis_h.append(float((seen & heart0[i]).sum() / max(int(heart0[i].sum()), 1)))
        X = torch.stack(Xs)
        Ma = segment(seg, X)
        Aa = pd.DataFrame([anatomy(m, tg) for m in Ma])
        e = ae_err(ae, X)
        p = classify(clf, X)
        t = knn_loo(feats(clf, X), F0)
        dctr = (Aa.ctr - base.ctr).abs()
        cm_change = ((Aa.ctr > 0.5) != (base.ctr > 0.5)) & Aa.ctr.notna() & base.ctr.notna()
        ch = (p > 0.5) != (p0 > 0.5)
        r = {"condition": c, "n": len(names),
             "wrong_side_pct": 100 * float((Aa.heart_offset < 0).mean()),
             "ctr_mean": float(Aa.ctr.mean()), "abs_dctr": float(dctr.mean()),
             "cm_status_change_per1000": 1000 * float(cm_change.mean()),
             "lung_visible": float(np.mean(vis_l)), "incomplete_lungs_pct": 100 * float((np.array(vis_l) < 0.95).mean()),
             "heart_visible": float(np.mean(vis_h)),
             "ae_flagged_pct": 100 * float((e > thr_e).mean()),
             "ae_auroc": roc_auc_score(np.r_[np.zeros(len(e0)), np.ones(len(e))], np.r_[e0, e]),
             "typ_flagged_pct": 100 * float((t > thr_t).mean()),
             "typ_auroc": roc_auc_score(np.r_[np.zeros(len(t0)), np.ones(len(t))], np.r_[t0, t]),
             **{f"read_change_{pp}_pct": 100 * float(ch[:, j].mean()) for j, pp in enumerate(PATH)},
             "read_change_any_pct": 100 * float(ch.any(1).mean())}
        summ.append(r); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        d = Aa.copy(); d["name"] = names; d["condition"] = c; d["lung_visible"] = vis_l; d["heart_visible"] = vis_h
        d["ae_err"] = e; d["typ"] = t; d["dctr"] = dctr; per.append(d)
    base["condition"] = "L0"; base["ae_err"] = e0; base["typ"] = t0
    pd.DataFrame(summ).to_csv(C.RESULTS_DIR / f"expert_checks{a.tag}.csv", index=False)
    pd.concat([base] + per).to_csv(C.RESULTS_DIR / f"expert_checks_per_image{a.tag}.csv", index=False)


if __name__ == "__main__":
    main()
