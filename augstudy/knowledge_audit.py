"""Knowledge audit: what does augmentation teach a model to BELIEVE about a chest radiograph?

K1 typicality   kNN distance (cosine, k=10; Sun et al. 2022) of a test image to the model's features of real training
                radiographs. AUROC(transformed > clean): ~1 = the model sees the transformed film as atypical,
                ~0.5 = it believes the transformed film is an ordinary radiograph.
K2 laterality   linear probe on frozen features, original vs mirrored (trained on training images, tested on test).
K3 quality      the same probe for non-diagnostic exposure and for blur.
K4 grounding    disease probe scores of positive images whose crop removed the lesion (exact pixel tracking) vs crops
                of negative images. AUROC ~0.5 = no evidence -> no disease (grounded); high = still "disease" when the
                lesion is gone (decision driven by context, not the finding).
K6 weights/CKA  supervised DenseNet-121 pairs fine-tuned from the same ImageNet weights with the same seed, differing
                only in augmentation; per-block relative weight deviation and linear CKA on clean test images,
                each against a clean-vs-clean (seed 0 vs seed 1) noise floor.
Usage: python knowledge_audit.py --part ssl|sup|weights
"""
import argparse
import re

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import config as C
from common import DEVICE, cached_images, get_splits, seed_everything, task_split, linear_cka
from evaluate_clinical import IDS, kept, lesion_masks
from levels import apply, level_transform
from torchvision.transforms import v2 as T

RES = C.RESULTS_DIR
S = 128
OPS = ["plausible", "flip", "exposure", "blur", "crop"]


# ------------------------------------------------------------------ transformations of the audit
def _extreme():
    lo, hi = (0.25, 0.5), (1.6, 1.9)
    r = lambda: float(np.random.uniform(*(lo if np.random.rand() < 0.5 else hi)))
    return r(), r()


def transform(op, x):
    """x [1,S,S] in [0,1] -> transformed view."""
    if op == "plausible":                         # the L1 recipe: control (clinically plausible)
        return torch.as_tensor(apply(level_transform("L1"), x)[0])
    if op == "flip":
        return TF.hflip(x)
    if op == "exposure":                          # clearly non-diagnostic exposure (beyond the L2 range)
        b, c = _extreme()
        return TF.adjust_contrast(TF.adjust_brightness(x, b), c).clamp(0, 1)
    if op == "blur":
        s = float(np.random.uniform(1.5, 2.0))
        return TF.gaussian_blur(x, [9, 9], [s, s])
    if op == "crop":                              # aggressive crop of the L3 recipe
        return torch.as_tensor(apply(T.RandomResizedCrop(S, scale=(0.2, 0.3), antialias=True), x)[0])
    raise ValueError(op)


def tensors(names):
    return torch.from_numpy(np.asarray(cached_images(names), dtype=np.float32) / 255.0).unsqueeze(1)


# ------------------------------------------------------------------ feature extractors
class SSLFeat:
    def __init__(self, run):
        from evaluate import load_encoder
        self.ck, self.bb, self.bank = load_encoder(run)
        self.name = run

    @torch.no_grad()
    def __call__(self, X, bs=256):
        out = []
        for i in range(0, len(X), bs):
            x = X[i:i + bs].to(DEVICE)
            out.append(self.bb(self.bank.stem(x, "base") if self.bank is not None else x).float().cpu())
        return torch.cat(out).numpy()


class SupFeat:
    def __init__(self, task, tag):
        from train_reference import load_reference
        self.m = load_reference(task, tag)
        self.name = f"ref_{task}{tag}"

    @torch.no_grad()
    def __call__(self, X, bs=64, block=None):
        from train_reference import prep
        out = []
        for i in range(0, len(X), bs):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = self.m.features(prep(X[i:i + bs].to(DEVICE)))
            out.append(F.adaptive_avg_pool2d(F.relu(f.float()), 1).flatten(1).cpu())
        return torch.cat(out).numpy()

    @torch.no_grad()
    def prob(self, X, bs=64):
        from train_reference import predict
        return predict(self.m, X, bs)


# ------------------------------------------------------------------ probes
def knn_score(fit, x, k=10):
    a = F.normalize(torch.from_numpy(fit), dim=1).to(DEVICE)
    b = F.normalize(torch.from_numpy(x), dim=1).to(DEVICE)
    out = []
    for i in range(0, len(b), 1024):
        s = b[i:i + 1024] @ a.t()
        out.append((1 - s.topk(k, dim=1).values[:, -1]).cpu())   # distance to the k-th nearest neighbour
    return torch.cat(out).numpy()


def lin_probe(Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(Xtr), ytr)
    return roc_auc_score(yte, clf.predict_proba(sc.transform(Xte))[:, 1])


def data(seed=0):
    rng = np.random.RandomState(seed)
    sp = get_splits()
    pool = list(sp["pool"])
    fit = list(rng.choice(pool, 1500, replace=False))
    rest = [n for n in pool if n not in set(fit)]
    ptr = list(rng.choice(rest, 600, replace=False))                   # probe-training images
    from common import build_index
    df = build_index()
    test = sorted(df[(df.split == "test") & df.ds.isin(["iu", "sz"])].name)
    return fit, ptr, test


def audit_model(fe, fit, ptr, test, seed=0):
    np.random.seed(seed); torch.manual_seed(seed)
    Xfit, Xptr, Xte = tensors(fit), tensors(ptr), tensors(test)
    Ffit, Fptr, Fte = fe(Xfit), fe(Xptr), fe(Xte)
    d_clean = knn_score(Ffit, Fte)
    row = {"model": fe.name}
    for op in OPS:
        Xt = torch.stack([transform(op, x) for x in Xte])
        Ft = fe(Xt)
        d_t = knn_score(Ffit, Ft)
        row[f"K1_typ_{op}"] = roc_auc_score(np.r_[np.zeros(len(d_clean)), np.ones(len(d_t))], np.r_[d_clean, d_t])
        if op in ("flip", "exposure", "blur"):
            Xpt = torch.stack([transform(op, x) for x in Xptr])
            Fpt = fe(Xpt)
            row[f"K{2 if op == 'flip' else 3}_probe_{op}"] = lin_probe(
                np.r_[Fptr, Fpt], np.r_[np.zeros(len(Fptr)), np.ones(len(Fpt))],
                np.r_[Fte, Ft], np.r_[np.zeros(len(Fte)), np.ones(len(Ft))])
    return row


def grounding(fe, task, prob_fn=None, M=10, seed=0):
    """K4 on sz_tb or js_nodule. prob_fn: X -> P(disease); default = linear probe on fe features."""
    np.random.seed(seed); torch.manual_seed(seed)
    les = lesion_masks()
    sp = task_split(task)
    if prob_fn is None:
        clf_X = fe(tensors(sp["train"][0])); sc = StandardScaler().fit(clf_X)
        clf = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(clf_X), sp["train"][1])
        prob_fn = lambda X: clf.predict_proba(sc.transform(fe(X)))[:, 1]
    names, y = sp["test"]
    X = tensors(names)
    tf = T.RandomResizedCrop(S, scale=(0.2, 1.0), antialias=True)
    removed, keptv, neg = [], [], []
    for i, n in enumerate(names):
        for _ in range(M):
            if y[i] == 1 and n in les:
                xa, (idv,) = apply(tf, X[i], [IDS])
                k = kept(idv.reshape(-1), IDS[0][torch.from_numpy(les[n])])
                if k < 0.1:
                    removed.append(torch.as_tensor(xa))
                elif k >= 0.9:
                    keptv.append(torch.as_tensor(xa))
            elif y[i] == 0:
                neg.append(torch.as_tensor(apply(tf, X[i])[0]))
    pr, pk, pn = (prob_fn(torch.stack(v)) for v in (removed, keptv, neg))
    auc = lambda a, b: roc_auc_score(np.r_[np.zeros(len(b)), np.ones(len(a))], np.r_[b, a])
    return {"model": fe.name, "task": task, "n_removed": len(pr), "n_kept": len(pk), "n_neg": len(pn),
            "K4_removed_vs_neg": auc(pr, pn), "K4_kept_vs_neg": auc(pk, pn)}


# ------------------------------------------------------------------ K6
def block_params(sd):
    groups = {}
    for k, v in sd.items():
        if not v.is_floating_point() or "running" in k or "num_batches" in k:
            continue
        m = re.match(r"features\.(conv0|norm0|denseblock\d|transition\d|norm5)", k)
        g = m.group(1) if m else ("classifier" if k.startswith("classifier") else None)
        if g:
            groups.setdefault(g, []).append(v.flatten().float())
    return {g: torch.cat(v) for g, v in groups.items()}


def weights_and_cka(tasks=("iu_cardiomegaly", "sz_tb")):
    import torchvision
    from train_reference import REF_DIR, prep
    init = block_params(torchvision.models.densenet121(weights="IMAGENET1K_V1").state_dict())
    rows = []
    blocks = ["conv0", "denseblock1", "transition1", "denseblock2", "transition2", "denseblock3", "transition3",
              "denseblock4", "classifier"]
    for task in tasks:
        tags = {"L0 seed 1 (floor)": "_s1", "L1": "_L1", "L2": "_L2", "L3": "_L3"}
        base_sd = torch.load(REF_DIR / f"ref_{task}.pt", map_location="cpu")
        base = block_params(base_sd)
        names, _ = task_split(task)["test"]
        X = tensors(names[:500])
        acts0 = block_acts(base_sd, X)
        for lab, tag in tags.items():
            sd = torch.load(REF_DIR / f"ref_{task}{tag}.pt", map_location="cpu")
            other = block_params(sd)
            acts = block_acts(sd, X)
            for b in blocks:
                r = {"task": task, "model": lab, "block": b,
                     "rel_weight_dev": float((other[b] - base[b]).norm() / base[b].norm()),
                     "moved_from_init": float((other[b] - init[b]).norm() / init[b].norm())
                     if b in init and init[b].shape == other[b].shape else np.nan,
                     "cka_vs_L0": float(linear_cka(acts0[b], acts[b])) if b in acts else np.nan}
                rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "knowledge_weights_cka.csv", index=False)
    print(out.pivot_table(index=["task", "block"], columns="model", values=["rel_weight_dev", "cka_vs_L0"]).round(3).to_string())


@torch.no_grad()
def block_acts(sd, X, bs=50):
    from train_reference import build, prep
    m = build(); m.load_state_dict(sd); m = m.to(DEVICE).eval()
    acts, hooks = {}, []
    for name, mod in m.features.named_children():
        if name.startswith(("denseblock", "transition")) or name == "conv0":
            hooks.append(mod.register_forward_hook(
                lambda mm, i, o, n=name: acts.setdefault(n, []).append(F.adaptive_avg_pool2d(o.float(), 1).flatten(1).cpu())))
    for i in range(0, len(X), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            m(prep(X[i:i + bs].to(DEVICE)))
    for h in hooks:
        h.remove()
    return {k: torch.cat(v) for k, v in acts.items()}


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["ssl", "sup", "weights"])
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    seed_everything(0)
    if a.part == "weights":
        weights_and_cka(); raise SystemExit
    fit, ptr, test = data()
    rows, grd = [], []
    if a.part == "ssl":
        runs = a.runs or [f"{m}_{c}_L3_sae_e100_s0" for m in ("simclr", "moco", "byol")
                          for c in ("none", "safe", "moderate", "standard", "cacl-L2-noknow", "cacl-L3-noknow")]
        for r in runs:
            fe = SSLFeat(r)
            rows.append(audit_model(fe, fit, ptr, test)); print(rows[-1], flush=True)
            for t in ("sz_tb", "js_nodule"):
                grd.append(grounding(fe, t)); print(grd[-1], flush=True)
    else:
        for task in ("iu_cardiomegaly", "sz_tb"):
            for tag in ("", "_s1", "_L1", "_L2", "_L3"):
                fe = SupFeat(task, tag)
                rows.append(audit_model(fe, fit, ptr, test)); print(rows[-1], flush=True)
                if task == "sz_tb":
                    grd.append(grounding(fe, task, prob_fn=fe.prob)); print(grd[-1], flush=True)
    pd.DataFrame(rows).to_csv(RES / f"knowledge_{a.part}{a.tag}.csv", index=False)
    pd.DataFrame(grd).to_csv(RES / f"knowledge_grounding_{a.part}{a.tag}.csv", index=False)
