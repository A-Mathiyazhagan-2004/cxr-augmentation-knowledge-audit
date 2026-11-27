"""
Stage 1: base SAE on the clean (train-patient) pool -- trained once, shared.
Stage 2: the 4 loss-specific branches fine-tuned JOINTLY from the base with

  L^(k) = L_base + lambda_k L_k + beta L_sparse + lambda_rep L_rep^(k)
          + lambda_div * mean_{j in N(k)} CKA(F_k, F_j),   N(k) = other branches + base

Joint training is required because the diversity term couples the branches.
With --lambda-div 0 --lambda-rep 0 the branches are independent, which
reproduces the v1 recipe on the clean split ("v1clean").

Examples
  python train_bank.py --tag v2
  python train_bank.py --tag v1clean --lambda-k 0.01 --lambda-div 0 --lambda-rep 0
  python train_bank.py --tag abl_div0 --lambda-div 0          # ablation
"""
import argparse
import csv
import itertools
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

import config as C
from common import (DEVICE, SAE, ArrayDataset, Repulsion, base_loss, branch_loss,
                    cached_images, get_splits, linear_cka, load_sae, psnr,
                    seed_everything, spatial_samples, ssim_map)

p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
p.add_argument("--lambda-k", type=float, default=C.LAMBDA_K)
p.add_argument("--lambda-div", type=float, default=C.LAMBDA_DIV)
p.add_argument("--div-target", type=float, default=C.DIV_TARGET)
p.add_argument("--lambda-rep", type=float, default=C.LAMBDA_REP)
p.add_argument("--rep-type", default=C.REP_TYPE, choices=["uniformity", "hinge"])
p.add_argument("--sparsity", type=float, default=C.SPARSITY_WEIGHT)
p.add_argument("--epochs", type=int, default=C.BRANCH_EPOCHS)
p.add_argument("--level", type=int, default=C.FEATURE_LEVEL)
p.add_argument("--init-noise", type=float, default=C.INIT_NOISE)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
C.REP_TYPE = args.rep_type
seed_everything(args.seed)

splits = get_splits()
val_names = sorted(splits["val_df"]["name"])[:512]          # monitoring only
val = torch.from_numpy(np.array(cached_images(val_names), dtype=np.float32) / 255).unsqueeze(1)


def make_loader(names):
    return torch.utils.data.DataLoader(
        ArrayDataset(cached_images(names)), batch_size=C.BANK_BATCH, shuffle=True,
        drop_last=True, num_workers=C.NUM_WORKERS, pin_memory=True,
        persistent_workers=C.NUM_WORKERS > 0)


print(f"Device {DEVICE} | base pool {len(splits['base_pool'])} (whole NIH minus held-out "
      f"patients) | branch pool {len(splits['branch_pool'])} (partial train) | val {len(val)}")


@torch.no_grad()
def val_metrics(model):
    model.eval()
    ss, ps = [], []
    for i in range(0, len(val), 64):
        x = val[i:i + 64].to(DEVICE)
        r, _, _ = model(x)
        ss.append(ssim_map(x, r).mean((1, 2, 3)).cpu()); ps.append(psnr(x, r).cpu())
    model.train()
    return torch.cat(ss).mean().item(), torch.cat(ps).mean().item()


# ------------------------------------------------------------ stage 1: base
base_path = C.BANKS_DIR / "base_sae.pt"
if not base_path.exists():
    print("=" * 70, "\nTraining base SAE on the clean split")
    loader = make_loader(splits["base_pool"])
    base = SAE().to(DEVICE)
    opt = torch.optim.Adam(base.parameters(), lr=C.BANK_LR_BASE)
    hist = []
    for ep in range(1, C.BASE_EPOCHS + 1):
        t0, tot, n = time.time(), 0.0, 0
        for x, _ in loader:
            x = x.to(DEVICE, non_blocking=True)
            rec, enc, dec = base(x)
            loss, _, _ = base_loss(x, rec, enc, dec)
            if args.sparsity > 0:
                loss = loss + args.sparsity * enc[3].abs().mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item() * len(x); n += len(x)
        s, ps = val_metrics(base)
        hist.append({"epoch": ep, "loss": tot / n, "val_ssim": s, "val_psnr": ps})
        print(f"[base] {ep:03d} loss={tot/n:.6f} val SSIM={s:.4f} PSNR={ps:.2f} ({time.time()-t0:.0f}s)")
        torch.save({"state_dict": base.state_dict(), "epoch": ep, "history": hist}, base_path)
    with open(C.BANKS_DIR / "base_history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=hist[0]); w.writeheader(); w.writerows(hist)
else:
    print(f"Reusing clean base: {base_path}")

if args.tag == "base_only":
    raise SystemExit

# ------------------------------------------------------------ stage 2: branches
out = C.BANKS_DIR / args.tag
out.mkdir(parents=True, exist_ok=True)
json.dump(vars(args), open(out / "args.json", "w"), indent=2)

base = load_sae(base_path)                       # frozen reference
for q in base.parameters():
    q.requires_grad_(False)
# Reference features must use the SAME BatchNorm mode as the branches (batch
# statistics); otherwise CKA(branch, base) < 1 even at identical weights.
# momentum=0 keeps the base's running statistics untouched.
base.train()
for mod in base.modules():
    if isinstance(mod, torch.nn.BatchNorm2d):
        mod.momentum = 0.0

names = list(C.BRANCHES)
branches, reps = {}, {}
for b in names:
    m = load_sae(base_path).train()
    if args.init_noise > 0:
        with torch.no_grad():
            for q in m.parameters():
                q.add_(torch.randn_like(q) * q.std().clamp_min(1e-8) * args.init_noise)
    branches[b] = m
    reps[b] = Repulsion().to(DEVICE)

loader = make_loader(splits["branch_pool"])
params = [q for m in branches.values() for q in m.parameters()]
opt = torch.optim.Adam(params, lr=C.BANK_LR_BRANCH)
L = args.level - 1
pairs = list(itertools.combinations(names + ["base"], 2))   # 10 pairs incl. base
hist = []

for ep in range(1, args.epochs + 1):
    t0 = time.time()
    agg = {k: 0.0 for k in ["total", "div"] + [f"{b}_{t}" for b in names
                                                for t in ("base", "k", "rep")]}
    cka_acc = {pr: 0.0 for pr in pairs}
    n = 0
    for x, _ in loader:
        x = x.to(DEVICE, non_blocking=True)
        with torch.no_grad():
            feats = {"base": spatial_samples(base(x)[1][L])}
        total = 0.0
        for b, m in branches.items():
            rec, enc, dec = m(x)
            lb, _, _ = base_loss(x, rec, enc, dec)
            lk = branch_loss(b, x, rec)
            lr = reps[b](enc[3]) if args.lambda_rep > 0 else torch.zeros((), device=DEVICE)
            total = total + lb + args.lambda_k * lk + args.lambda_rep * lr
            if args.sparsity > 0:
                total = total + args.sparsity * enc[3].abs().mean()
            feats[b] = spatial_samples(enc[L])
            agg[f"{b}_base"] += lb.item(); agg[f"{b}_k"] += lk.item(); agg[f"{b}_rep"] += lr.item()

        # diversity: each pair (a,c) appears in N(a) and N(c) -> weight 2/|N|
        div = 0.0
        for a, c in pairs:
            ck = linear_cka(feats[a], feats[c])
            cka_acc[(a, c)] += ck.item()
            term = F.relu(ck - args.div_target) if args.div_target > 0 else ck
            div = div + term * (2 if "base" not in (a, c) else 1)
        div = div / len(names)            # = sum_k mean_{j in N(k)} CKA(F_k,F_j)
        if args.lambda_div > 0:
            total = total + args.lambda_div * div

        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
        agg["total"] += total.item(); agg["div"] += float(div); n += 1

    row = {"epoch": ep, **{k: v / n for k, v in agg.items()},
           **{f"cka_{a}_{c}": v / n for (a, c), v in cka_acc.items()}}
    for b, m in branches.items():
        row[f"{b}_val_ssim"], row[f"{b}_val_psnr"] = val_metrics(m)
    hist.append(row)
    mean_cka = np.mean([row[f"cka_{a}_{c}"] for a, c in pairs])
    print(f"[{args.tag}] ep {ep:03d} total={row['total']:.4f} meanCKA={mean_cka:.3f} "
          + " ".join(f"{b}:SSIM={row[b+'_val_ssim']:.3f}" for b in names)
          + f" ({time.time()-t0:.0f}s)")
    for b, m in branches.items():
        torch.save({"state_dict": m.state_dict(), "epoch": ep, "branch": b,
                    "args": vars(args)}, out / f"sae_{b}.pt")

with open(out / "history.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=hist[0]); w.writeheader(); w.writerows(hist)
print("Saved bank to", out)
