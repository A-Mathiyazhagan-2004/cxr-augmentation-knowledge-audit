"""Clinical audit of the augmentation levels (model-free geometry + reference-classifier confidence).

geometry   per level, M random draws per annotated image; every pixel carries a unique id so we know
           exactly which original pixels survive a view:
             lesion_kept     fraction of lesion pixels still in the view (Shenzhen TB lesion masks, JSRT nodules)
             lesion_lost     P(lesion_kept < 0.1)
             pair_discordant P(one view keeps >= 50% of the lesion while the other keeps < 10%)
             lung_kept       fraction of lung-field pixels in the view (Montgomery lung masks)
             laterality_swap P(the two lungs appear in the opposite left-right order to the original image)
             out_of_field    fraction of view pixels that come from outside the radiograph (padding)
confidence reference DenseNet-121 trained on clean images (train_reference.py); per level, K draws of every
           test image: AUROC, mean drop of the true-class probability, decision-flip rate (Youden threshold on
           clean val), ECE; for Shenzhen TB positives also confidence vs lesion_kept.
fd         Frechet distance between reference-model features of clean and augmented test images.
Usage: python evaluate_clinical.py --parts geometry confidence fd
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import linalg
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, roc_curve

import config as C
from common import DEVICE, build_index, cached_images, seed_everything, task_split
from levels import LEVELS, apply, level_transform
from train_reference import REF_TASKS, load_reference, predict, prep, to_tensor

S = C.IMAGE_SIZE
RES = C.RESULTS_DIR
SZ_MASKS = C.DATA_ROOT / "Shenzhen Hospital CXR Set/Annotations/masks"
MG_MASKS = C.DATA_ROOT / "Montgomery County CXR Set/MontgomerySet/ManualMask"
JSRT_PIXEL_MM = 0.175          # JSRT: 2048 x 2048 matrix, 0.175 mm pixels
IDS = torch.arange(1, S * S + 1, dtype=torch.int64).view(1, S, S)


def _mask(path_or_paths):
    paths = path_or_paths if isinstance(path_or_paths, list) else [path_or_paths]
    m = np.zeros((S, S), bool)
    for p in paths:
        with Image.open(p) as im:
            m |= np.asarray(im.convert("L").resize((S, S), Image.Resampling.NEAREST)) > 0
    return m


def lesion_masks():
    """name -> bool [S,S] lesion mask (Shenzhen lesion masks, JSRT nodule discs)."""
    out = {}
    by_img = {}
    for f in sorted(os.listdir(SZ_MASKS)):
        by_img.setdefault(f[:13], []).append(str(SZ_MASKS / f))
    for k, v in by_img.items():
        m = _mask(v)
        if m.any():
            out[f"sz/{k}.png"] = m
    df = build_index()
    yy, xx = np.mgrid[0:S, 0:S]
    for r in df[(df.ds == "js") & (df.js_nodule == 1)].itertuples():
        rad = max(r.nod_size_mm / 2 / JSRT_PIXEL_MM / 2048 * S, 1.0)
        out[r.name] = (xx - r.nod_x * S) ** 2 + (yy - r.nod_y * S) ** 2 <= rad ** 2
    return out


def lung_masks():
    """name -> (left, right) bool masks (patient's left / right lung), Montgomery."""
    out = {}
    for f in sorted(os.listdir(MG_MASKS / "leftMask")):
        out[f"mg/{f}"] = (_mask(str(MG_MASKS / "leftMask" / f)), _mask(str(MG_MASKS / "rightMask" / f)))
    return out


def ids_in_view(tf, x):
    _, (idv,) = apply(tf, x, [IDS])
    return idv.reshape(-1)


def kept(idv, region_ids):
    present = torch.zeros(S * S + 1, dtype=torch.bool)
    present[idv] = True
    return present[region_ids].float().mean().item()


def geometry(M=50, seed=0):
    seed_everything(seed)
    les, lungs = lesion_masks(), lung_masks()
    names = sorted(les) + sorted(lungs)
    arr = dict(zip(names, cached_images(names)))
    xs = (torch.arange(S * S + 1) - 1) % S          # column of every original pixel id (id 0 = padding)
    rows = []
    for lv in LEVELS:
        tf = level_transform(lv)
        for n in sorted(les):
            x = torch.from_numpy(arr[n] / 255.0).float().unsqueeze(0)
            rid = IDS[0][torch.from_numpy(les[n])]
            ks, oof = [], []
            for _ in range(M):
                idv = ids_in_view(tf, x)
                ks.append(kept(idv, rid)); oof.append((idv == 0).float().mean().item())
            ks = np.array(ks)
            a, b = ks[0::2], ks[1::2]
            rows.append({"level": lv, "name": n, "ds": n[:2], "kind": "lesion",
                         "lesion_kept": ks.mean(), "lesion_lost": (ks < 0.1).mean(),
                         "pair_discordant": (((a >= 0.5) & (b < 0.1)) | ((b >= 0.5) & (a < 0.1))).mean(),
                         "out_of_field": np.mean(oof)})
        for n in sorted(lungs):
            x = torch.from_numpy(arr[n] / 255.0).float().unsqueeze(0)
            L, R = (IDS[0][torch.from_numpy(m)] for m in lungs[n])
            both = torch.cat([L, R])
            orig_order = bool(xs[L].float().mean() < xs[R].float().mean())   # Montgomery 'leftMask' = image-left lung
            kp, sw, oof = [], [], []
            for _ in range(M):
                idv = ids_in_view(tf, x)
                kp.append(kept(idv, both)); oof.append((idv == 0).float().mean().item())
                pos = torch.arange(S * S).remainder(S).float()       # view column of every view pixel
                inL, inR = torch.isin(idv, L), torch.isin(idv, R)
                if inL.any() and inR.any():
                    # swap = the two lungs' left-right order differs from the unaugmented image (convention-free)
                    sw.append(float((pos[inL].mean() < pos[inR].mean()) != orig_order))
            rows.append({"level": lv, "name": n, "ds": "mg", "kind": "lung", "lung_kept": np.mean(kp),
                         "laterality_swap": np.mean(sw) if sw else np.nan,
                         "one_lung_missing": 1 - len(sw) / M, "out_of_field": np.mean(oof)})
        print("geometry", lv, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "clinical_geometry_per_image.csv", index=False)
    summ = df.groupby(["level", "kind", "ds"]).mean(numeric_only=True).reset_index()
    summ.to_csv(RES / "clinical_geometry.csv", index=False)
    print(summ.round(3).to_string())


def ece(y, p, bins=10):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e


def confidence(K=10, seed=0, tag="", levels=None, out_tag=""):
    seed_everything(seed)
    les = lesion_masks()
    rows, link = [], []
    for task in REF_TASKS:
        m = load_reference(task, tag)
        sp = task_split(task)
        yva, pva = sp["val"][1], predict(m, to_tensor(sp["val"][0]))
        fpr, tpr, thr = roc_curve(yva, pva)
        t = thr[np.argmax(tpr - fpr)]
        names, y = sp["test"]
        X = to_tensor(names)
        p0 = predict(m, X)
        pt0 = np.where(y == 1, p0, 1 - p0)
        for lv in (levels or LEVELS):
            tf = level_transform(lv)
            aucs, drops, flips, eces = [], [], [], []
            for k in range(K):
                Xa, kp = [], []
                for i, n in enumerate(names):
                    if n in les:
                        xa, (idv,) = apply(tf, X[i], [IDS])
                        kp.append(kept(idv.reshape(-1), IDS[0][torch.from_numpy(les[n])]))
                    else:
                        xa, _ = apply(tf, X[i]); kp.append(np.nan)
                    Xa.append(torch.as_tensor(xa))
                p = predict(m, torch.stack(Xa))
                pt = np.where(y == 1, p, 1 - p)
                aucs.append(roc_auc_score(y, p)); drops.append(np.mean(pt0 - pt))
                flips.append(np.mean((p >= t) != (p0 >= t))); eces.append(ece(y, p))
                for n_, yi, k_, d in zip(names, y, kp, pt0 - pt):
                    if not np.isnan(k_):
                        link.append({"task": task, "level": lv, "name": n_, "y": yi, "lesion_kept": k_, "conf_drop": d})
            rows.append({"task": task, "level": lv, "auroc_clean": roc_auc_score(y, p0),
                         "auroc_aug": np.mean(aucs), "auroc_aug_sd": np.std(aucs),
                         "true_conf_drop": np.mean(drops), "decision_flip": np.mean(flips),
                         "ece_clean": ece(y, p0), "ece_aug": np.mean(eces)})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RES / f"clinical_confidence{tag}{out_tag}.csv", index=False)
    L = pd.DataFrame(link)
    L.to_csv(RES / f"clinical_conf_vs_lesion{tag}{out_tag}.csv", index=False)
    for (task, lv), g in L[L.y == 1].groupby(["task", "level"]):
        if g.lesion_kept.nunique() > 1:
            r = spearmanr(g.lesion_kept, g.conf_drop)
            print(f"{task} {lv}: n={len(g)} spearman(lesion_kept, conf_drop)={r.correlation:.3f} p={r.pvalue:.2g}; "
                  f"drop | kept<0.1 = {g[g.lesion_kept < 0.1].conf_drop.mean():.3f}, "
                  f"drop | kept>=0.5 = {g[g.lesion_kept >= 0.5].conf_drop.mean():.3f}")


@torch.no_grad()
def feats(m, X, bs=64):
    out = []
    for i in range(0, len(X), bs):
        f = m.features(prep(X[i:i + bs].to(DEVICE)))
        out.append(F.adaptive_avg_pool2d(F.relu(f), 1).flatten(1).float().cpu())
    return torch.cat(out).numpy()


def frechet(a, b):
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cs, _ = linalg.sqrtm(s1 @ s2, disp=False)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs.real))


def fd(seed=0):
    seed_everything(seed)
    rows = []
    for task in REF_TASKS:
        m = load_reference(task)
        X = to_tensor(task_split(task)["test"][0])
        f0 = feats(m, X)
        half = len(X) // 2
        base = frechet(f0[:half], f0[half:])            # clean-vs-clean floor (split halves)
        for lv in LEVELS:
            tf = level_transform(lv)
            Xa = torch.stack([torch.as_tensor(apply(tf, x)[0]) for x in X])
            rows.append({"task": task, "level": lv, "fd": frechet(f0, feats(m, Xa)), "fd_clean_floor": base})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RES / "clinical_fd.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="*", default=["geometry", "confidence", "fd"])
    ap.add_argument("--ref-tag", default="", help="e.g. _L1: reference classifiers trained with L1 augmentation")
    ap.add_argument("--levels", nargs="*", default=None, help="levels or single ops (levels.OPS)")
    ap.add_argument("--out-tag", default="")
    a = ap.parse_args()
    for p in a.parts:
        if p == "confidence":
            confidence(tag=a.ref_tag, levels=a.levels, out_tag=a.out_tag)
        else:
            {"geometry": geometry, "fd": fd}[p]()
