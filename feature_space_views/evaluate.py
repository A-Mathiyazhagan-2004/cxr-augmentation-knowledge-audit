"""
Linear-probe evaluation of a pretrained backbone.

For every task and label budget (100/500/1000 per class) a logistic-regression
probe is trained on frozen embeddings; C is selected on the patient-disjoint
validation set; AUROC is reported on the official test list with a 95%
bootstrap CI. Test-set probabilities are saved for DeLong tests (analysis.py).

Example: python evaluate.py --run simclr_v2_L3_sae_s0
         python evaluate.py --all            # every checkpoint in SSL_DIR
"""
import argparse
import csv

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import config as C
from common import DEVICE, LEVEL_SHAPE, ArrayDataset, FeatureBank, FusedBank, cached_images, get_splits, task_split
from pretrain_ssl import FeatureResNet, pixel_resnet18
from stats import bootstrap_ci

RESULTS = C.RESULTS_DIR / "auroc.csv"
FIELDS = ["run", "method", "condition", "level", "stem", "seed", "task", "budget",
          "auroc", "ci_lo", "ci_hi", "best_C", "val_auroc"]


def load_encoder(run, stem_mode=C.TEST_STEM):
    ck = torch.load(C.SSL_DIR / f"{run}.pt", map_location=DEVICE, weights_only=False)
    level, stem = ck["level"], ck["stem"]
    if ck.get("cmv"):                         # cross-member views: single-member 128-ch input
        bank = FusedBank(ck["bank"], level=level)
        bank.mean.copy_(ck["feat_mean"].to(DEVICE)); bank.std.copy_(ck["feat_std"].to(DEVICE))
        bb = FeatureResNet(LEVEL_SHAPE[level][0])
        bb.load_state_dict(ck["backbone"]); bb.to(DEVICE).eval()
        bank.eval(); bank.cmv = True
        return ck, bb, bank
    if ck.get("fused"):                       # v5: test input = all branch features, no dropout
        bank = FusedBank(ck["bank"], level=level)
        bank.mean.copy_(ck["feat_mean"].to(DEVICE)); bank.std.copy_(ck["feat_std"].to(DEVICE))
        bb = FeatureResNet(bank.out_channels)
        bb.load_state_dict(ck["backbone"]); bb.to(DEVICE).eval()
        return ck, bb, bank.eval()
    bb = pixel_resnet18() if stem == "pixel" else FeatureResNet(LEVEL_SHAPE[level][0])
    bb.load_state_dict(ck["backbone"]); bb.to(DEVICE).eval()
    bank = None
    if stem == "sae":
        # test-time input = frozen base encoder (default) or mean of all bank members
        excl = tuple(C.BRANCHES) if stem_mode == "base" else \
            tuple(x for x in ck["args"].get("exclude", "").split(",") if x)
        bank = FeatureBank(ck["bank"], level=level, exclude=excl)
        bank.mean.copy_(ck["feat_mean"].to(DEVICE))   # identical normalisation to pretraining
        bank.std.copy_(ck["feat_std"].to(DEVICE))
    return ck, bb, bank


@torch.no_grad()
def embed(bb, bank, names, mode=C.TEST_STEM):
    arr = cached_images(names)
    dl = torch.utils.data.DataLoader(ArrayDataset(arr), batch_size=256, num_workers=C.NUM_WORKERS)
    out = []
    for x, _ in dl:
        x = x.to(DEVICE)
        if getattr(bank, "cmv", False) and mode == "mean":   # average embedding over all members
            out.append(torch.stack([bb(f) for f in bank.all_members(x)]).mean(0).cpu())
        elif getattr(bank, "cmv", False):
            out.append(bb(bank.stem(x, "base")).cpu())
        else:
            out.append(bb(bank.stem(x, mode) if bank is not None else x).cpu())
    return torch.cat(out).numpy()


def probe(Xtr, ytr, Xva, yva, Xte):
    sc = StandardScaler().fit(Xtr)
    Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    best = (-1, None, None)
    for c in [1e-4, 1e-3, 1e-2, 1e-1, 1, 10]:
        clf = LogisticRegression(C=c, max_iter=5000).fit(Xtr, ytr)
        v = roc_auc_score(yva, clf.predict_proba(Xva)[:, 1])
        if v > best[0]:
            best = (v, c, clf)
    return best[0], best[1], best[2].predict_proba(Xte)[:, 1]


def evaluate(run, stem_mode=C.TEST_STEM):
    ck, bb, bank = load_encoder(run, stem_mode)
    seed = ck["args"]["seed"]
    if ck["args"].get("bank"):              # operator run on a non-default bank, e.g. v3+safe@v5
        ck["condition"] = f"{ck['condition']}@{ck['args']['bank']}"
    rows = []
    for task in C.DOWNSTREAM_TASKS:
        cache = {}
        for budget in C.LABEL_BUDGETS:
            sp = task_split(task, budget, seed)   # label subset depends on seed
            for part in ("train", "val", "test"):
                key = (part, tuple(sp[part][0]) if part == "train" else part)
                if key not in cache:
                    cache[key] = embed(bb, bank, sp[part][0], stem_mode)
            Xtr = cache[("train", tuple(sp["train"][0]))]
            va, auc_c, pte = probe(Xtr, sp["train"][1], cache[("val", "val")], sp["val"][1],
                                   cache[("test", "test")])
            yte = sp["test"][1]
            auc = roc_auc_score(yte, pte)
            lo, hi = bootstrap_ci(yte, pte, seed=seed)
            tag = f"{run}{'' if stem_mode == C.TEST_STEM else '_stem-' + stem_mode}"
            np.savez_compressed(C.RESULTS_DIR / f"pred_{tag}_{task}_b{budget}.npz", y=yte, p=pte)
            row = {"run": tag, "method": ck["method"], "condition": ck["condition"],
                   "level": ck["level"], "stem": ck["stem"], "seed": seed, "task": task,
                   "budget": budget, "auroc": auc, "ci_lo": lo, "ci_hi": hi,
                   "best_C": auc_c, "val_auroc": va}
            print(f"{tag} {task} b={budget}: AUROC {auc:.4f} [{lo:.4f}, {hi:.4f}]")
            rows.append(row)
    new = not RESULTS.exists()
    with open(RESULTS, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--stem-mode", default=C.TEST_STEM, choices=["base", "mean"])
    a = ap.parse_args()
    runs = sorted(p.stem for p in C.SSL_DIR.glob("*.pt")) if a.all else [a.run]
    for r in runs:
        evaluate(r, a.stem_mode)
