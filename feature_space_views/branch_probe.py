"""Diagnostic: how much diagnostic information is in each bank member's features, and in all of them together?
Linear probe directly on frozen SAE features (no SSL). Features: level-3 maps average-pooled to 4x4 (128*16 = 2048-d)."""
import sys
sys.path.insert(0, ".")
import numpy as np, torch, torch.nn.functional as F
import config as C
from common import DEVICE, FeatureBank, cached_images, task_split, get_splits, ArrayDataset
from evaluate import probe
from sklearn.metrics import roc_auc_score

bank = FeatureBank("v2", level=3)
pool = cached_images(get_splits()["pool"])
bank.fit_stats(torch.utils.data.DataLoader(ArrayDataset(pool), batch_size=64, shuffle=True))


@torch.no_grad()
def feats(names):
    arr = cached_images(names)
    out = []
    for i in range(0, len(arr), 128):
        x = torch.from_numpy(arr[i:i + 128].astype(np.float32) / 255).unsqueeze(1).to(DEVICE)
        Fk = bank.feats(x)                                   # [K,B,C,H,W]
        out.append(F.adaptive_avg_pool2d(Fk.flatten(0, 1), 4).view(Fk.shape[0], Fk.shape[1], -1).cpu())
    return torch.cat(out, 1).numpy()                         # [K,N,2048]


names = bank.names
rows = []
for task in C.DOWNSTREAM_TASKS:
    for budget in [100, 600]:
        sp = task_split(task, budget, 0)
        Ftr, Fva, Fte = feats(sp["train"][0]), feats(sp["val"][0]), feats(sp["test"][0])
        res = {}
        for k, n in enumerate(names):
            _, _, p = probe(Ftr[k], sp["train"][1], Fva[k], sp["val"][1], Fte[k])
            res[n] = roc_auc_score(sp["test"][1], p)
        cat = lambda A: A.transpose(1, 0, 2).reshape(A.shape[1], -1)
        _, _, p = probe(cat(Ftr), sp["train"][1], cat(Fva), sp["val"][1], cat(Fte))
        res["concat_all"] = roc_auc_score(sp["test"][1], p)
        _, _, p = probe(Ftr.mean(0), sp["train"][1], Fva.mean(0), sp["val"][1], Fte.mean(0))
        res["mean_all"] = roc_auc_score(sp["test"][1], p)
        print(task, budget, {k: round(v, 3) for k, v in res.items()}, flush=True)
        rows.append(res)
print("MEAN", {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]})
