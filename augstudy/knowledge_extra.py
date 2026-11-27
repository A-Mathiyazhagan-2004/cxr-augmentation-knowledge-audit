"""Clinical consequences of augmentation-taught invariance (extends knowledge_audit.py).

K7 lesion side      linear probe (5-fold CV) on frozen features: is the lesion in the patient's left or right lung?
                    JSRT nodule centres and Shenzhen lesion masks; lesions within 6% of the midline or bilateral
                    (<80% of lesion pixels on one side) are excluded. ~0.5 = the model cannot say which side.
K8 stress tests     fixed operating point = 90% specificity on clean test negatives of the task.
   S1 flip          flipped normal films accepted as typical: kNN distance below the 95th percentile of clean
                    test films (dextrocardia / mislabelled side-marker proxy), per 1000 films.
   S2 under-exposure normal films brightened (x -> x**g, g in [0.5, 0.6]: less blackening, whiter lungs; mimics
                    congestion/opacity, Broder p. 215): extra false positives per 1000 normals vs clean.
   S3 collimation   cardiomegaly positives cropped to the upper 55% of the film (cardiac silhouette largely
                    excluded): positives called negative per 1000, and share of those calls made confidently.
K9 selective        test set + 25% degraded copies (non-diagnostic exposure, strong blur, aggressive crop).
                    abstain_auroc = AUROC of (1 - confidence) for flagging degraded films (0.5 = no warning);
                    degraded_confident = share of degraded films read with p<0.1 or p>0.9.
Usage: python knowledge_extra.py --part ssl|sup [--runs ...] [--tag x]
"""
import argparse

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from common import seed_everything, task_split
from evaluate_clinical import lesion_masks
from knowledge_audit import RES, S, SSLFeat, SupFeat, data, knn_score, tensors, transform

TASKS = ["iu_cardiomegaly", "iu_opacity", "sz_tb", "js_nodule"]


def side_labels():
    les = lesion_masks()
    names, y = [], []
    half = S // 2
    for n, m in les.items():
        m = np.asarray(m, bool)
        tot = m.sum()
        if tot == 0:
            continue
        left_img = m[:, :half].sum() / tot                   # image-left = patient's right (PA convention)
        cx = np.argwhere(m)[:, 1].mean() / S
        if abs(cx - 0.5) < 0.06 or max(left_img, 1 - left_img) < 0.8:
            continue
        names.append(n); y.append(int(left_img < 0.5))       # 1 = patient's left lung
    return names, np.array(y)


def cv_auroc(X, y, seed=0):
    p = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        sc = StandardScaler().fit(X[tr])
        p[te] = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(X[tr]), y[tr]).predict_proba(
            sc.transform(X[te]))[:, 1]
    return roc_auc_score(y, p)


def task_prob(fe, task):
    if isinstance(fe, SupFeat):
        return fe.prob
    n, y = task_split(task)["train"]
    Xf = fe(tensors(n)); sc = StandardScaler().fit(Xf)
    clf = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(Xf), y)
    return lambda X: clf.predict_proba(sc.transform(fe(X)))[:, 1]


def underexpose(x):
    g = float(np.random.uniform(0.5, 0.6))
    return x.clamp(0, 1) ** g


def collimate(x):
    h = int(round(0.55 * S))
    return TF.resize(x[:, :h, :], [S, S], antialias=True)


def degrade(x):
    return transform(["exposure", "blur", "crop"][np.random.randint(3)], x)


def consequences(fe, tasks, fit, test, seed=0):
    np.random.seed(seed); torch.manual_seed(seed)
    rows = []
    # S1 flip acceptance (task independent)
    Ffit = fe(tensors(fit))
    Xte = tensors(test)
    d_clean = knn_score(Ffit, fe(Xte))
    thr = np.quantile(d_clean, 0.95)
    d_flip = knn_score(Ffit, fe(torch.stack([transform("flip", x) for x in Xte])))
    d_dark = knn_score(Ffit, fe(torch.stack([underexpose(x) for x in Xte])))
    base = {"model": fe.name, "S1_flip_accepted_per1000": 1000 * float((d_flip < thr).mean()),
            "S2_underexp_accepted_per1000": 1000 * float((d_dark < thr).mean())}
    for task in tasks:
        prob = task_prob(fe, task)
        n, y = task_split(task)["test"]
        X = tensors(n)
        p = prob(X)
        t = np.quantile(p[y == 0], 0.90)                     # 90% specificity on clean negatives
        r = dict(base, task=task, auroc_clean=roc_auc_score(y, p))
        Xn = X[y == 0]
        pd_ = prob(torch.stack([underexpose(x) for x in Xn]))
        r["S2_extra_FP_per1000"] = 1000 * (float((pd_ >= t).mean()) - float((p[y == 0] >= t).mean()))
        r["S2_mean_prob_shift"] = float(pd_.mean() - p[y == 0].mean())
        if task == "iu_cardiomegaly":
            Xp = X[y == 1]
            pc = prob(torch.stack([collimate(x) for x in Xp]))
            miss = pc < t
            r["S3_clean_miss_per1000"] = 1000 * float((p[y == 1] < t).mean())
            r["S3_collimated_miss_per1000"] = 1000 * float(miss.mean())
            r["S3_confident_miss_share"] = float((pc[miss] < 0.1).mean()) if miss.any() else np.nan
        # K9 selective prediction
        k = max(1, len(n) // 4)
        idx = np.random.choice(len(n), k, replace=False)
        pdg = prob(torch.stack([degrade(X[i]) for i in idx]))
        conf_c, conf_d = np.abs(p - 0.5) * 2, np.abs(pdg - 0.5) * 2
        r["K9_abstain_auroc"] = roc_auc_score(np.r_[np.zeros(len(conf_c)), np.ones(len(conf_d))],
                                              np.r_[-conf_c, -conf_d])
        r["K9_degraded_confident"] = float(((pdg < 0.1) | (pdg > 0.9)).mean())
        r["K9_clean_confident"] = float(((p < 0.1) | (p > 0.9)).mean())
        rows.append(r); print(r, flush=True)
    return rows


def side_probe(fe, names, y):
    return {"model": fe.name, "n": len(y), "n_left": int(y.sum()), "K7_side_auroc": cv_auroc(fe(tensors(names)), y)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["ssl", "sup"])
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    seed_everything(0)
    fit, _, test = data()
    sn, sy = side_labels()
    print("side probe images:", len(sy), "left:", int(sy.sum()), flush=True)
    side, cons = [], []
    if a.part == "ssl":
        # raw-pixel reference for the side probe
        Xp = tensors(sn); Xp = torch.nn.functional.avg_pool2d(Xp, 4).flatten(1).numpy()
        side.append({"model": "raw_pixels_32x32", "n": len(sy), "n_left": int(sy.sum()), "K7_side_auroc": cv_auroc(Xp, sy)})
        print(side[-1], flush=True)
        for r in a.runs:
            fe = SSLFeat(r)
            side.append(side_probe(fe, sn, sy)); print(side[-1], flush=True)
            cons += consequences(fe, TASKS, fit, test)
    else:
        for task in ("iu_cardiomegaly", "sz_tb"):
            for tag in ("", "_s1", "_L1", "_L2", "_L3"):
                fe = SupFeat(task, tag)
                side.append(dict(side_probe(fe, sn, sy), task=task)); print(side[-1], flush=True)
                cons += consequences(fe, [task], fit, test)
    pd.DataFrame(side).to_csv(RES / f"knowledge_side_{a.part}{a.tag}.csv", index=False)
    pd.DataFrame(cons).to_csv(RES / f"knowledge_consequences_{a.part}{a.tag}.csv", index=False)
