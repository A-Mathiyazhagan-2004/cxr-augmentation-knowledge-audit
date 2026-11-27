"""Real-acquisition check on NIH ChestX-ray14 (evaluation only; no NIH pretraining of the SSL encoders).

Real patient positioning is not an augmentation. AP films are typically portable and often taken supine or
semi-erect (Broder 2011, p. 192); supine/AP technique magnifies the heart and mimics cardiomegaly and congestion
(pp. 197-198, 215-216, Table 5-7). For every encoder we ask:
  1. disease probes (effusion, cardiomegaly vs No Finding), trained on AP+PA, tested separately on AP and PA films;
  2. ap_normal_excess: mean probe probability of AP normals minus PA normals (does AP technique alone raise the
     disease score?);
  3. a view probe (AP vs PA): is the acquisition still recognisable from the representation (the reader must
     recognise patient position before interpreting, p. 199)?
Images: NIH_front_1000 train (probe train / 10% patients val) and test (held out from every model, including the
frozen autoencoder stem).
"""
import argparse
import csv
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import config as C
from common import DEVICE, ArrayDataset, _load_resized
from evaluate import load_encoder, probe
from stats import bootstrap_ci

NIH = C.DATA_ROOT / "NIH dataset"
PART = C.DATA_ROOT / "NIH_front_1000"
OUT = C.RESULTS_DIR / "acquisition.csv"
FIELDS = ["run", "method", "condition", "seed", "task", "subset", "auroc", "ci_lo", "ci_hi", "n_pos", "n_neg",
          "ap_normal_excess"]


def meta():
    vp = pd.read_csv(NIH / "Data_Entry_2017.csv")[["Image Index", "View Position"]]
    out = {}
    for part in ("train", "test"):
        d = pd.read_csv(PART / part / f"{part}_labels.csv").merge(vp, on="Image Index")
        d["path"] = [str(PART / part / "images" / n) for n in d["Image Index"]]
        d = d[d["View Position"].isin(["AP", "PA"])].reset_index(drop=True)
        out[part] = d
    tr = out["train"]
    pats = np.array(sorted(tr["Patient ID"].unique()))
    rng = np.random.RandomState(42); rng.shuffle(pats)
    va_p = set(pats[:len(pats) // 10])
    return tr[~tr["Patient ID"].isin(va_p)].reset_index(drop=True), \
        tr[tr["Patient ID"].isin(va_p)].reset_index(drop=True), out["test"]


def images(df, tag):
    f = C.CACHE_DIR / f"nih_acq_{tag}_{len(df)}.npy"
    if not f.exists():
        with Pool(8) as p:
            arr = np.stack(list(p.imap(_load_resized, df["path"].tolist(), chunksize=16)))
        np.save(f, arr)
    return np.load(f, mmap_mode="r")


@torch.no_grad()
def embed(bb, bank, arr):
    dl = torch.utils.data.DataLoader(ArrayDataset(arr), batch_size=256, num_workers=C.NUM_WORKERS)
    return torch.cat([bb(bank.stem(x.to(DEVICE), "base")).cpu() for x, _ in dl]).numpy()


def labels(df, task):
    if task == "view":
        return np.ones(len(df), bool), (df["View Position"] == "AP").values.astype(int)
    nf = df["Finding Labels"] == "No Finding"
    pos = df["Finding Labels"].str.contains(task.capitalize())
    keep = (nf | pos).values
    return keep, pos.values.astype(int)


def run_one(run, data, arrs):
    ck, bb, bank = load_encoder(run)
    seed = ck["args"]["seed"]
    X = {k: embed(bb, bank, arrs[k]) for k in arrs}
    rows = []
    for task in ("effusion", "cardiomegaly", "view"):
        m = {k: labels(data[k], task) for k in data}
        _, _, pte = probe(X["tr"][m["tr"][0]], m["tr"][1][m["tr"][0]],
                          X["va"][m["va"][0]], m["va"][1][m["va"][0]], X["te"][m["te"][0]])
        te = data["te"][m["te"][0]]
        y = m["te"][1][m["te"][0]]
        ap = (te["View Position"] == "AP").values
        excess = float(pte[ap & (y == 0)].mean() - pte[~ap & (y == 0)].mean()) if task != "view" else np.nan
        subsets = {"all": np.ones(len(y), bool)} if task == "view" else {"all": np.ones(len(y), bool), "AP": ap, "PA": ~ap}
        for name, s in subsets.items():
            auc = roc_auc_score(y[s], pte[s])
            lo, hi = bootstrap_ci(y[s], pte[s], seed=seed)
            rows.append({"run": run, "method": ck["method"], "condition": ck["condition"], "seed": seed,
                         "task": task, "subset": name, "auroc": auc, "ci_lo": lo, "ci_hi": hi,
                         "n_pos": int(y[s].sum()), "n_neg": int((1 - y[s]).sum()), "ap_normal_excess": excess})
            print(f"{run} {task} {name}: {auc:.3f} [{lo:.3f},{hi:.3f}] n+={int(y[s].sum())}"
                  + ("" if task == "view" else f" ap_excess={excess:+.3f}"), flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None, help="default: every *_e100_s0 checkpoint")
    a = ap.parse_args()
    tr, va, te = meta()
    data = {"tr": tr, "va": va, "te": te}
    arrs = {k: images(d, k) for k, d in data.items()}
    print({k: (len(d), d["View Position"].value_counts().to_dict()) for k, d in data.items()})
    runs = a.runs or sorted(p.stem for p in C.SSL_DIR.glob("*_e100_s0.pt"))
    done = set(pd.read_csv(OUT)["run"]) if OUT.exists() else set()
    for r in runs:
        if r in done:
            continue
        rows = run_one(r, data, arrs)
        new = not OUT.exists()
        with open(OUT, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerows(rows)
