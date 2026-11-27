"""Blinded radiologist rating set: 100 test-split radiographs, each shown once under one augmentation condition,
plus 10 repeats for intra-rater reliability. Images at 512x512; hidden key written separately.
Usage: python make_rating_set.py OUT_DIR KEY_CSV
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import tv_tensors

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]) if __import__("pathlib").Path(__file__).parent.name == "analysis" else str(__import__("pathlib").Path(__file__).resolve().parent))
from common import build_index, image_index  # noqa: E402
from levels import level_transform  # noqa: E402

N = 512
OUT, KEY = Path(sys.argv[1]), Path(sys.argv[2])
(OUT / "images").mkdir(parents=True, exist_ok=True)
rng = np.random.RandomState(2026)
torch.manual_seed(2026)

COND = {"L0": 16, "L1": 14, "L2": 14, "L3": 14, "flip": 7, "rot20": 7, "crop40": 7, "crop20": 7,
        "jit08": 7, "blur2": 7}
assert sum(COND.values()) == 100

df = build_index()
df = df[df.split == "test"].copy()
lab = {"iu": ["iu_cardiomegaly", "iu_opacity", "iu_atelectasis", "iu_effusion"], "sz": ["sz_tb"],
       "mg": ["mg_tb"], "js": ["js_nodule"]}
df["abnormal"] = [int(np.nansum([r[c] for c in lab[r.ds]]) > 0) for _, r in df.iterrows()]
picks = []
for ds, n in (("iu", 40), ("sz", 25), ("mg", 20), ("js", 15)):
    d = df[df.ds == ds]
    a, b = d[d.abnormal == 1], d[d.abnormal == 0]
    na = min(len(a), n // 2)
    picks += list(a.sample(na, random_state=1).name) + list(b.sample(n - na, random_state=1).name)
picks = list(rng.permutation(picks))
conds = list(rng.permutation([c for c, k in COND.items() for _ in range(k)]))
paths = image_index()
idmap = torch.arange(1, N * N + 1, dtype=torch.int32).reshape(1, N, N)

rows, imgs = [], []
for name, c in zip(picks, conds):
    with Image.open(paths[name]) as im:
        x = torch.from_numpy(np.asarray(im.convert("L").resize((N, N), Image.Resampling.BILINEAR),
                                        dtype=np.float32) / 255).unsqueeze(0)
    tf = level_transform(c, N)
    if c == "L0":
        y, ids = x, idmap
    else:
        y, ids = tf(tv_tensors.Image(x), tv_tensors.Mask(idmap))
    ids = ids[0].long()
    v = ids[ids > 0] - 1
    cols = (v % N).float()
    # flipped if the original column index decreases left->right across the view
    left, right = ids[:, : N // 2], ids[:, N // 2:]
    lc = ((left[left > 0] - 1) % N).float().mean() if (left > 0).any() else torch.tensor(np.nan)
    rc = ((right[right > 0] - 1) % N).float().mean() if (right > 0).any() else torch.tensor(np.nan)
    flipped = bool(lc > rc)
    field = float(torch.unique(v).numel() / (N * N))
    a = (torch.as_tensor(y)[0].clamp(0, 1).numpy() * 255).round().astype(np.uint8)
    imgs.append(a)
    r = df[df.name == name].iloc[0]
    rows.append({"source": name, "dataset": r.ds, "abnormal": int(r.abnormal), "condition": c,
                 "flipped": flipped, "field_visible": round(field, 3), "repeat_of": ""})

order = list(rng.permutation(100))
rep = list(rng.choice(100, 10, replace=False))
seq = [(i, "") for i in order]
for j in rep:                                    # repeats placed in the second half, not adjacent to the original
    pos = rng.randint(55, len(seq) + 1)
    seq.insert(pos, (j, "R"))
key = []
for k, (i, flag) in enumerate(seq, 1):
    rid = f"R{k:03d}"
    Image.fromarray(imgs[i]).save(OUT / "images" / f"{rid}.png")
    e = dict(rows[i], id=rid, item=i)
    key.append(e)
key = pd.DataFrame(key)
first = key.drop_duplicates("item").set_index("item")["id"]
key["repeat_of"] = [first[it] if first[it] != rid else "" for it, rid in zip(key["item"], key["id"])]
key = key[["id", "item", "repeat_of", "source", "dataset", "abnormal", "condition", "flipped", "field_visible"]]
KEY.parent.mkdir(parents=True, exist_ok=True)
key.to_csv(KEY, index=False)
print(len(key), "images;", key.condition.value_counts().to_dict(), "repeats:", (key.repeat_of != "").sum())
print("flipped:", int(key.flipped.sum()), "abnormal:", int(key.abnormal.sum()))
