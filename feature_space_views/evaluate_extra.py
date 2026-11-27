"""Extra-findings evaluation of frozen SSL models (no retraining).

The curated partial dataset (PARTIAL_ROOT) is balanced over all 14 ChestX-ray14 findings and is
patient-disjoint between train/val/test. For every finding we run the same protocol as evaluate.py:
"No Finding" vs. finding, logistic-regression probe on standardised embeddings, C chosen on validation
AUROC, budgets 100/300/600 labelled images per class (capped by availability; Hernia has ~160).
In addition, a 14-label multi-label probe (one-vs-rest, all curated training images, C chosen on
validation macro-AUROC) reports macro test AUROC as task "multilabel14".

Usage: python evaluate_extra.py --conditions safe v3+safe standard --seeds 0 1 2
       python evaluate_extra.py --runs simclr_safe_L3_sae_e20_s0
Writes outputs/results/auroc_extra.csv (appends; skips runs already present).
"""
import argparse
import csv
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, ".")
import config as C
from common import get_splits, task_split
from evaluate import embed, load_encoder

FINDINGS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion", "Emphysema", "Fibrosis",
            "Hernia", "Infiltration", "Mass", "Nodule", "Pleural_Thickening", "Pneumonia", "Pneumothorax"]
BUDGETS = [100, 300, 600]
CS = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10]
OUT = C.RESULTS_DIR / "auroc_extra.csv"
FIELDS = ["run", "method", "condition", "seed", "task", "budget", "n_train", "n_test_pos", "auroc", "val_auroc", "C"]

for f in FINDINGS:                       # register every finding as a binary task for task_split
    C.DOWNSTREAM_TASKS.setdefault(f.lower(), ("No Finding", f))


def probe(Xtr, ytr, Xva, yva, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    best = (-1, None, None)
    for c in CS:
        clf = LogisticRegression(C=c, max_iter=5000).fit(Xtr, ytr)
        v = roc_auc_score(yva, clf.predict_proba(Xva)[:, 1])
        if v > best[0]:
            best = (v, c, clf)
    return roc_auc_score(yte, best[2].predict_proba(Xte)[:, 1]), best[0], best[1]


def multilabel(E, s):
    """One-vs-rest over 14 findings on all curated training images; macro AUROC."""
    def XY(df):
        return np.stack([E[n] for n in df["name"]]), df[FINDINGS].values.astype(int)
    Xtr, Ytr = XY(s["train_df"]); Xva, Yva = XY(s["val_df"]); Xte, Yte = XY(s["test_df"])
    sc = StandardScaler().fit(Xtr)
    Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    best = (-1, None, None)
    for c in CS:
        P = []
        clfs = [LogisticRegression(C=c, max_iter=5000).fit(Xtr, Ytr[:, k]) for k in range(len(FINDINGS))]
        v = np.mean([roc_auc_score(Yva[:, k], m.predict_proba(Xva)[:, 1]) for k, m in enumerate(clfs)])
        if v > best[0]:
            best = (v, c, clfs)
    te = np.mean([roc_auc_score(Yte[:, k], m.predict_proba(Xte)[:, 1]) for k, m in enumerate(best[2])])
    return te, best[0], best[1], len(Xtr)


def run_model(run):
    ck, bb, bank = load_encoder(run)
    seed = ck["args"]["seed"]
    cond = ck["condition"] + (f"@{ck['args']['bank']}" if ck["args"].get("bank") else "")
    s = get_splits()
    names = sorted(set(s["train_df"]["name"]) | set(s["val_df"]["name"]) | set(s["test_df"]["name"]))
    E = dict(zip(names, embed(bb, bank, names)))
    rows = []
    for f in FINDINGS:
        for b in BUDGETS:
            sp = task_split(f.lower(), b, seed)
            X = {k: np.stack([E[n] for n in sp[k][0]]) for k in ("train", "val", "test")}
            auc, va, c = probe(X["train"], sp["train"][1], X["val"], sp["val"][1], X["test"], sp["test"][1])
            rows.append({"run": run, "method": ck["method"], "condition": cond, "seed": seed, "task": f.lower(),
                         "budget": b, "n_train": len(sp["train"][1]), "n_test_pos": int(sp["test"][1].sum()),
                         "auroc": round(auc, 5), "val_auroc": round(va, 5), "C": c})
        m = np.mean([r["auroc"] for r in rows if r["task"] == f.lower()])
        print(f"{run} {f}: mean test AUROC {m:.4f}", flush=True)
    te, va, c, n = multilabel(E, s)
    rows.append({"run": run, "method": ck["method"], "condition": cond, "seed": seed, "task": "multilabel14",
                 "budget": "all", "n_train": n, "n_test_pos": -1, "auroc": round(te, 5), "val_auroc": round(va, 5), "C": c})
    print(f"{run} multilabel14: macro test AUROC {te:.4f}", flush=True)
    new = not OUT.exists()
    with open(OUT, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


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
    for r in runs:
        if r in done:
            print("[skip]", r); continue
        if not (C.SSL_DIR / f"{r}.pt").exists():
            print("[missing]", r); continue
        run_model(r)
