"""Reference ('clinical proxy') classifiers used ONLY to audit augmentations, never for SSL.

One ImageNet DenseNet-121 per task, fine-tuned on CLEAN images with no augmentation, so that its
confidence is not trained to be invariant to any augmentation level. Model selection on val AUROC.
Usage: python train_reference.py [--tasks iu_cardiomegaly sz_tb ...]
"""
import argparse
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.metrics import roc_auc_score

import config as C
from common import DEVICE, cached_images, seed_everything, task_split

REF_DIR = C.OUT_DIR / "reference"
REF_DIR.mkdir(exist_ok=True)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
REF_TASKS = ["iu_cardiomegaly", "iu_opacity", "iu_atelectasis", "sz_tb", "js_nodule"]


def prep(x):
    """x: [B,1,128,128] in [0,1] -> ImageNet-normalised [B,3,224,224]."""
    x = F.interpolate(x, size=224, mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def build():
    m = torchvision.models.densenet121(weights="IMAGENET1K_V1")
    m.classifier = nn.Linear(m.classifier.in_features, 1)
    return m


def load_reference(task, tag=""):
    m = build()
    m.load_state_dict(torch.load(REF_DIR / f"ref_{task}{tag}.pt", map_location=DEVICE))
    return m.to(DEVICE).eval()


def to_tensor(names):
    return torch.from_numpy(np.asarray(cached_images(names), dtype=np.float32) / 255.0).unsqueeze(1)


@torch.no_grad()
def predict(m, X, bs=64):
    out = []
    for i in range(0, len(X), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.sigmoid(m(prep(X[i:i + bs].to(DEVICE))).float().squeeze(1)).cpu())
    return torch.cat(out).numpy()


def train(task, epochs=25, bs=32, lr=1e-4, seed=0, aug="none"):
    tag = ("" if aug == "none" else f"_{aug}") + ("" if seed == 0 else f"_s{seed}")
    if aug != "none":
        from levels import apply, level_transform
        tf = level_transform(aug)
    seed_everything(seed)
    sp = task_split(task)
    Xtr, ytr = to_tensor(sp["train"][0]), torch.tensor(sp["train"][1], dtype=torch.float32)
    Xva, yva = to_tensor(sp["val"][0]), sp["val"][1]
    m = build().to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    pw = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1), device=DEVICE)
    best, hist = -1, []
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            xb = Xtr[idx]
            if aug != "none":
                xb = torch.stack([torch.as_tensor(apply(tf, x)[0]) for x in xb])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = m(prep(xb.to(DEVICE))).float().squeeze(1)
            loss = F.binary_cross_entropy_with_logits(logit, ytr[idx].to(DEVICE), pos_weight=pw)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        m.eval()
        va = roc_auc_score(yva, predict(m, Xva))
        hist.append(va)
        if va > best:
            best = va
            torch.save(m.state_dict(), REF_DIR / f"ref_{task}{tag}.pt")
        print(f"[{task}] ep {ep + 1:02d} val AUROC {va:.4f} (best {best:.4f})", flush=True)
    m = load_reference(task, tag)
    te = roc_auc_score(sp["test"][1], predict(m, to_tensor(sp["test"][0])))
    info = {"task": task, "best_val_auroc": best, "test_auroc": te, "val_history": hist}
    json.dump(info, open(REF_DIR / f"ref_{task}{tag}.json", "w"), indent=1)
    print(f"[{task}] TEST AUROC {te:.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=REF_TASKS)
    ap.add_argument("--aug", default="none", choices=["none", "L1", "L2", "L3"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    tag = ("" if a.aug == "none" else f"_{a.aug}") + ("" if a.seed == 0 else f"_s{a.seed}")
    for t in a.tasks:
        if not (REF_DIR / f"ref_{t}{tag}.json").exists():
            train(t, aug=a.aug, seed=a.seed)
