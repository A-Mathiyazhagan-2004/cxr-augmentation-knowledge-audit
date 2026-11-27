"""Label-efficiency curves: linear-probe test AUROC vs labelled images per class.

Budgets 10..100 (step 10) and 200..600 (step 100). For every budget, R random label subsets are drawn
from the full curated training pool of the task; the probe's C is chosen on the validation set.
Embeddings are computed once per (model, task).
Usage: python label_efficiency.py --runs <run> [<run> ...] [--repeats 20]
       python label_efficiency.py --conditions safe v3+safe-v5bank standard --seed 0
Writes rows to outputs/results/label_eff.csv (appends; one row per model x task x budget x repeat).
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
from common import task_split
from evaluate import embed, load_encoder

BUDGETS = list(range(10, 101, 10)) + list(range(200, 601, 100))
OUT = C.RESULTS_DIR / "label_eff.csv"
FIELDS = ["run", "method", "condition", "seed", "task", "budget", "repeat", "auroc", "val_auroc", "C"]


def probe(Xtr, ytr, Xva, yva, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    best = (-1, None, None)
    for c in [1e-4, 1e-3, 1e-2, 1e-1, 1, 10]:
        clf = LogisticRegression(C=c, max_iter=5000).fit(Xtr, ytr)
        v = roc_auc_score(yva, clf.predict_proba(Xva)[:, 1])
        if v > best[0]:
            best = (v, c, clf)
    return roc_auc_score(yte, best[2].predict_proba(Xte)[:, 1]), best[0], best[1]


def run_model(run, repeats):
    ck, bb, bank = load_encoder(run)
    seed = ck["args"]["seed"]
    cond = ck["condition"] + (f"@{ck['args']['bank']}" if ck["args"].get("bank") else "")
    rows = []
    for task in C.DOWNSTREAM_TASKS:
        sp = task_split(task, None, seed)                      # full training pool
        names, y = sp["train"]
        Xpool = embed(bb, bank, names)
        Xva, Xte = embed(bb, bank, sp["val"][0]), embed(bb, bank, sp["test"][0])
        neg, pos = np.where(y == 0)[0], np.where(y == 1)[0]
        for b in BUDGETS:
            for r in range(repeats):
                rng = np.random.RandomState(10_000 * seed + 100 * r + b)
                idx = np.concatenate([rng.choice(neg, min(b, len(neg)), replace=False),
                                      rng.choice(pos, min(b, len(pos)), replace=False)])
                auc, va, c = probe(Xpool[idx], y[idx], Xva, sp["val"][1], Xte, sp["test"][1])
                rows.append({"run": run, "method": ck["method"], "condition": cond, "seed": seed, "task": task,
                             "budget": b, "repeat": r, "auroc": auc, "val_auroc": va, "C": c})
            m = np.mean([q["auroc"] for q in rows if q["task"] == task and q["budget"] == b])
            print(f"{run} {task} b={b}: mean AUROC {m:.4f}", flush=True)
    new = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--conditions", nargs="*", default=[], help="run-name tags, e.g. safe v3+safe-v5bank")
    ap.add_argument("--methods", nargs="*", default=["simclr", "moco", "byol", "simsiam", "barlow", "vicreg", "dino"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=20)
    a = ap.parse_args()
    runs = list(a.runs) + [f"{m}_{c}_L3_sae_e20_s{a.seed}" for c in a.conditions for m in a.methods]
    done = set()
    if OUT.exists():
        import pandas as pd
        done = set(pd.read_csv(OUT).run)
    for r in runs:
        if r in done:
            print("[skip]", r); continue
        if not (C.SSL_DIR / f"{r}.pt").exists():
            print("[missing]", r); continue
        run_model(r, a.repeats)
