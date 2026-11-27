"""Gate for a bank: do its members carry diagnostic information beyond the base?
Linear probe on frozen level-3 features (avg-pooled 4x4) of each member, of base+each member,
and of all members concatenated. Decisions use VALIDATION AUROC; test is reported for reference.
Usage: python probe_bank.py <bank tag> [seeds...]"""
import sys
sys.path.insert(0, ".")
import numpy as np, torch, torch.nn.functional as F
import config as C
from common import DEVICE, FusedBank, cached_images, task_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

tag = sys.argv[1]
seeds = [int(s) for s in sys.argv[2:]] or [0]
bank = FusedBank(tag)
names = bank.names


@torch.no_grad()
def feats(nm):
    arr = cached_images(nm)
    out = []
    for i in range(0, len(arr), 128):
        x = torch.from_numpy(arr[i:i + 128].astype(np.float32) / 255).unsqueeze(1).to(DEVICE)
        Fk = bank.feats(x)
        out.append(F.adaptive_avg_pool2d(Fk.flatten(0, 1), 4).view(Fk.shape[0], Fk.shape[1], -1).cpu())
    return torch.cat(out, 1).numpy()


def probe(Xtr, ytr, Xva, yva, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    best = (-1, None)
    for c in [1e-3, 1e-2, 1e-1]:
        clf = LogisticRegression(C=c, max_iter=3000).fit(Xtr, ytr)
        v = roc_auc_score(yva, clf.predict_proba(Xva)[:, 1])
        if v > best[0]:
            best = (v, clf)
    return best[0], roc_auc_score(yte, best[1].predict_proba(Xte)[:, 1])


cat = lambda A, idx: A[idx].transpose(1, 0, 2).reshape(A.shape[1], -1)
rows = []
for seed in seeds:
    for task in C.DOWNSTREAM_TASKS:
        for budget in [100, 600]:
            sp = task_split(task, budget, seed)
            Ftr, Fva, Fte = feats(sp["train"][0]), feats(sp["val"][0]), feats(sp["test"][0])
            y = (sp["train"][1], sp["val"][1], sp["test"][1])
            res = {}
            sets = {n: [k] for k, n in enumerate(names)}
            sets.update({f"base+{n}": [0, k] for k, n in enumerate(names) if k > 0})
            sets["all"] = list(range(len(names)))
            for key, idx in sets.items():
                va, te = probe(cat(Ftr, idx), y[0], cat(Fva, idx), y[1], cat(Fte, idx), y[2])
                res[key] = (va, te)
            print(seed, task, budget, " ".join(f"{k}={v[0]:.3f}/{v[1]:.3f}" for k, v in res.items()), flush=True)
            rows.append(res)
print("\nMEAN (val / test) over tasks x budgets x seeds:")
for k in rows[0]:
    print(f"  {k:14s} val={np.mean([r[k][0] for r in rows]):.4f}  test={np.mean([r[k][1] for r in rows]):.4f}")
