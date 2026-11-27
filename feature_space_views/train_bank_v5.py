"""
v5 bank: content-specialised branches on a shared frozen stem.

* The base SAE is trained once on the full NIH collection (train_bank.py, banks/base_sae.pt).
* Every branch copies the base, FREEZES encoder stages 1-2 (generic low-level filters,
  shared by all members, so their level-3 channels stay comparable) and trains only
  enc3, enc4 and the decoder on the SMALL curated training split.
* Each branch reconstructs a different, label-free target so that it is forced to encode
  different image content (not just a different fidelity weighting of the same content):

    hf     high-pass detail   t = clip(0.5 + 4 (x - G_1.5 * x))    L1 + (1 - SSIM)
    lf     low-pass structure t = G_3 * x                          MSE + (1 - SSIM)
    clahe  local contrast     t = CLAHE(x) (clip 2.0, 8x8 tiles)   MSE + (1 - SSIM)
    mask   inpainting         input: 50 % of 16x16 patches hidden; MSE on hidden pixels

Usage:  python train_bank_v5.py --tag v5 [--branches hf lf clahe mask] [--epochs 30]
"""
import argparse
import json
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import config as C
from common import (DEVICE, ArrayDataset, cached_images, get_splits, load_sae, psnr,
                    seed_everything, ssim_map)

p = argparse.ArgumentParser()
p.add_argument("--tag", default="v5")
p.add_argument("--branches", nargs="+", default=["hf", "lf", "clahe", "mask"])
p.add_argument("--epochs", type=int, default=C.BRANCH_EPOCHS)
p.add_argument("--freeze", type=int, default=2, help="number of frozen encoder stages")
p.add_argument("--lr", type=float, default=C.BANK_LR_BRANCH)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
seed_everything(args.seed)
out = C.BANKS_DIR / args.tag
out.mkdir(parents=True, exist_ok=True)
json.dump({**vars(args), "members": ["base"] + args.branches}, open(out / "members.json", "w"), indent=2)


def gauss(x, sigma):
    k = int(2 * round(3 * sigma) + 1)
    t = torch.arange(k, device=x.device, dtype=x.dtype) - k // 2
    g = torch.exp(-t ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(1, 1, 1, k))
    return F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1))


_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def clahe_batch(x):
    a = (x.squeeze(1).cpu().numpy() * 255).astype(np.uint8)
    o = np.stack([_clahe.apply(im) for im in a]).astype(np.float32) / 255
    return torch.from_numpy(o).unsqueeze(1).to(x.device)


def patch_mask(x, patch=16, ratio=0.5):
    B, _, H, W = x.shape
    m = (torch.rand(B, 1, H // patch, W // patch, device=x.device) < ratio).float()
    return F.interpolate(m, size=(H, W), mode="nearest")         # 1 = hidden


def make_input_target(name, x):
    if name == "hf":
        return x, (0.5 + 4 * (x - gauss(x, 1.5))).clamp(0, 1), None
    if name == "lf":
        return x, gauss(x, 3.0), None
    if name == "clahe":
        return x, clahe_batch(x), None
    if name == "mask":
        m = patch_mask(x)
        return x * (1 - m) + 0.5 * m, x, m
    raise ValueError(name)


def loss_fn(name, rec, t, m):
    if name == "mask":
        return ((rec - t) ** 2 * m).sum() / m.sum().clamp_min(1)
    rec_term = F.l1_loss(rec, t) if name == "hf" else F.mse_loss(rec, t)
    return rec_term + (1 - ssim_map(t, rec).mean())


def freeze_stem(m, n):
    for blk in [m.enc1, m.enc2, m.enc3, m.enc4][:n]:
        blk.eval()
        for q in blk.parameters():
            q.requires_grad_(False)


splits = get_splits()
train = cached_images(splits["branch_pool"])
val = torch.from_numpy(np.array(cached_images(sorted(splits["val_df"]["name"])[:512]),
                                dtype=np.float32) / 255).unsqueeze(1)
loader = torch.utils.data.DataLoader(ArrayDataset(train), batch_size=C.BANK_BATCH, shuffle=True,
                                     drop_last=True, num_workers=C.NUM_WORKERS, pin_memory=True)
base_path = C.BANKS_DIR / "base_sae.pt"
print(f"branch pool {len(train)} images | frozen stages 1..{args.freeze} | branches {args.branches}")

for name in args.branches:
    m = load_sae(base_path).train()
    freeze_stem(m, args.freeze)
    opt = torch.optim.Adam([q for q in m.parameters() if q.requires_grad], lr=args.lr)
    n_train = sum(q.numel() for q in m.parameters() if q.requires_grad)
    print(f"[{name}] trainable params {n_train:,}")
    for ep in range(1, args.epochs + 1):
        m.train(); freeze_stem(m, args.freeze)
        t0, tot, n = time.time(), 0.0, 0
        for x, _ in loader:
            x = x.to(DEVICE, non_blocking=True)
            inp, t, msk = make_input_target(name, x)
            rec, _, _ = m(inp)
            loss = loss_fn(name, rec, t, msk)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item() * len(x); n += len(x)
        m.eval()
        with torch.no_grad():
            vs, vp = [], []
            for i in range(0, len(val), 64):
                x = val[i:i + 64].to(DEVICE)
                inp, t, msk = make_input_target(name, x)
                rec = m(inp)[0]
                vs.append(ssim_map(t, rec).mean().item()); vp.append(psnr(t, rec).mean().item())
        print(f"[{name}] ep {ep:03d} loss={tot/n:.5f} val target-SSIM={np.mean(vs):.4f} "
              f"PSNR={np.mean(vp):.2f} ({time.time()-t0:.0f}s)", flush=True)
        torch.save({"state_dict": m.state_dict(), "epoch": ep, "branch": name, "args": vars(args)},
                   out / f"sae_{name}.pt")
print("Saved v5 bank to", out)
