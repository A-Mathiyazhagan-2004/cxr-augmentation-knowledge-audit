"""Laterality / orientation retained by frozen SSL encoders (no retraining of the encoder).

For each model, curated train and test images are embedded as given and horizontally flipped, and as rotated by a
random angle in [-20, 20] degrees. Reported per model:
  flip_auroc  logistic probe (train split) separating original from mirrored embeddings, test AUROC
              (0.5 = the representation cannot tell left from right)
  flip_cos    mean cosine similarity between the embeddings of x and its mirror (1 = flip-invariant)
  rot_r2      ridge probe predicting the rotation angle, test R^2
Usage: python evaluate_orient.py --conditions safe v3+safe standard tav --seeds 0
Writes outputs/results/orient.csv (appends; skips runs already present).
"""
import argparse
import csv
import sys

import numpy as np
import torch
import torchvision.transforms.functional as TF
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, ".")
import config as C
from common import DEVICE, cached_images, get_splits
from evaluate import load_encoder

OUT = C.RESULTS_DIR / "orient.csv"
FIELDS = ["run", "method", "condition", "seed", "flip_auroc", "flip_cos", "rot_r2"]
N_TRAIN, N_TEST = 2000, 1000


@torch.no_grad()
def emb(bb, bank, arr, tf):
    out = []
    for i in range(0, len(arr), 128):
        x = torch.from_numpy(np.asarray(arr[i:i + 128], dtype=np.float32) / 255.0).unsqueeze(1).to(DEVICE)
        x = tf(x)
        out.append(bb(bank.stem(x) if bank is not None else x).float().cpu())
    return torch.cat(out).numpy()


def run_model(run, rng):
    ck, bb, bank = load_encoder(run)
    s = get_splits()
    tr = list(s["train_df"]["name"])[:N_TRAIN]
    te = list(s["test_df"]["name"])[:N_TEST]
    res = {}
    A = {k: cached_images(v) for k, v in (("tr", tr), ("te", te))}
    E = {k: emb(bb, bank, A[k], lambda x: x) for k in A}
    Ef = {k: emb(bb, bank, A[k], TF.hflip) for k in A}
    X = np.concatenate([E["tr"], Ef["tr"]]); y = np.r_[np.zeros(len(tr)), np.ones(len(tr))]
    Xt = np.concatenate([E["te"], Ef["te"]]); yt = np.r_[np.zeros(len(te)), np.ones(len(te))]
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=0.1, max_iter=5000).fit(sc.transform(X), y)
    res["flip_auroc"] = roc_auc_score(yt, clf.predict_proba(sc.transform(Xt))[:, 1])
    a, b = E["te"], Ef["te"]
    res["flip_cos"] = float(np.mean((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8)))
    th = {k: rng.uniform(-20, 20, len(A[k])) for k in A}
    Er = {}
    for k in A:
        parts = []
        for i in range(0, len(A[k]), 128):
            angs = th[k][i:i + 128]
            parts.append(emb(bb, bank, A[k][i:i + 128],
                             lambda x, angs=angs: torch.stack([TF.rotate(x[j], float(angs[j])) for j in range(len(x))])))
        Er[k] = np.concatenate(parts)
    sc = StandardScaler().fit(Er["tr"])
    reg = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(sc.transform(Er["tr"]), th["tr"])
    res["rot_r2"] = r2_score(th["te"], reg.predict(sc.transform(Er["te"])))
    row = {"run": run, "method": ck["method"], "condition": ck["condition"], "seed": ck["args"]["seed"],
           **{k: round(float(v), 4) for k, v in res.items()}}
    print(row, flush=True)
    new = not OUT.exists()
    with open(OUT, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--conditions", nargs="*", default=[])
    ap.add_argument("--methods", nargs="*", default=["simclr", "moco", "byol", "simsiam", "barlow", "vicreg", "dino"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    a = ap.parse_args()
    runs = list(a.runs) + [f"{m}_{c}_L3_sae_e20_s{s}" for s in a.seeds for c in a.conditions for m in a.methods]
    done = set()
    if OUT.exists():
        import pandas as pd
        done = set(pd.read_csv(OUT).run)
    rng = np.random.default_rng(0)
    for r in runs:
        if r in done:
            print("[skip]", r); continue
        if not (C.SSL_DIR / f"{r}.pt").exists():
            print("[missing]", r); continue
        run_model(r, rng)
