"""
Shared code: data split + cache, SAE, reconstruction losses (ported from the v1
notebook unchanged), CKA, repulsion, feature bank and view operator.
"""
import os
import json
import random
import math
import hashlib
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image, ImageFile

import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C

ImageFile.LOAD_TRUNCATED_IMAGES = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =====================================================================
# 1. DATA (augmentation study): Indiana, Shenzhen, Montgomery, JSRT
#    names are "<ds>/<file>"; patient-level 70/10/20 splits per dataset;
#    Montgomery is external (test only); JSRT is never used for pretraining.
# =====================================================================
ROOTS = {
    "iu": C.DATA_ROOT / "Indiana University CXR/images/images_normalized",
    "sz": C.DATA_ROOT / "Shenzhen Hospital CXR Set/CXR_png",
    "mg": C.DATA_ROOT / "Montgomery County CXR Set/MontgomerySet/CXR_png",
    "js": C.DATA_ROOT / "JSRT/images/images",
}


def image_index():
    """name -> absolute path."""
    return {n: str(ROOTS[n.split("/", 1)[0]] / n.split("/", 1)[1]) for n in build_index()["name"]}


_INDEX = None


def build_index():
    """One row per image: name, ds, patient, split, task label columns (NaN = not part of that task)."""
    global _INDEX
    if _INDEX is not None:
        return _INDEX
    f = C.CACHE_DIR / "study_index.csv"
    if f.exists():
        _INDEX = pd.read_csv(f)
        return _INDEX
    rows = []
    # Indiana: frontal views only; labels from the indexed 'Problems' field
    rep = pd.read_csv(C.DATA_ROOT / "Indiana University CXR/indiana_reports.csv").set_index("uid")
    prj = pd.read_csv(C.DATA_ROOT / "Indiana University CXR/indiana_projections.csv")
    for uid, fn in prj[prj.projection == "Frontal"][["uid", "filename"]].itertuples(index=False):
        probs = {t.strip() for t in str(rep.loc[uid, "Problems"]).split(";")}
        r = {"name": f"iu/{fn}", "ds": "iu", "patient": f"iu{uid}"}
        normal = probs == {"normal"}
        for task, term in C.IU_TERMS.items():
            r[task] = 0 if normal else (1 if term in probs else np.nan)
        rows.append(r)
    for ds, key in (("sz", "sz_tb"), ("mg", "mg_tb")):
        for fn in sorted(os.listdir(ROOTS[ds])):
            if fn.endswith(".png"):
                rows.append({"name": f"{ds}/{fn}", "ds": ds, "patient": ds + fn[:-6], key: int(fn[-5])})
    meta = pd.read_csv(C.DATA_ROOT / "JSRT/jsrt_metadata.csv")
    for r in meta.itertuples(index=False):
        nod = r.study_id.startswith("JPCLN")
        rows.append({"name": f"js/{r.study_id}", "ds": "js", "patient": "js" + r.study_id[:-4],
                     "js_nodule": int(nod),
                     "nod_x": r.x / 2048 if nod else np.nan, "nod_y": r.y / 2048 if nod else np.nan,
                     "nod_size_mm": r.size if nod else np.nan, "subtlety": r.subtlety if nod else np.nan})
    df = pd.DataFrame(rows)
    df["split"] = "train"
    for ds in ("iu", "sz", "js"):
        pats = sorted(df[df.ds == ds].patient.unique())
        rng = random.Random(C.SPLIT_SEED)
        rng.shuffle(pats)
        n = len(pats)
        val, test = set(pats[:int(0.1 * n)]), set(pats[int(0.1 * n):int(0.3 * n)])
        m = df.ds == ds
        df.loc[m & df.patient.isin(val), "split"] = "val"
        df.loc[m & df.patient.isin(test), "split"] = "test"
    df.loc[df.ds == "mg", "split"] = "test"          # external hospital
    df.to_csv(f, index=False)
    _INDEX = df
    return df


_SPLITS = None


def get_splits():
    """pool = unlabeled pretraining images (Indiana + Shenzhen train split). Patient-disjoint from val/test."""
    global _SPLITS
    if _SPLITS is not None:
        return _SPLITS
    df = build_index()
    pre = df[df.ds.isin(C.PRETRAIN_DS)]
    pool = sorted(pre[pre.split == "train"]["name"])
    val = sorted(pre[pre.split == "val"]["name"])
    held = set(df[df.split != "train"].patient)
    assert not set(df[df.name.isin(pool)].patient) & held
    _SPLITS = {"df": df, "pool": pool, "base_pool": pool, "branch_pool": pool,
               "val_df": pd.DataFrame({"name": val}), "train_df": df[df.split == "train"],
               "test_df": df[df.split == "test"]}
    return _SPLITS


def task_split(task, budget=None, seed=0):
    """(names, labels) for train/val/test. budget = max labelled train images per class (None = all).
    Task 'mg_tb' is external: probe trained/validated on Shenzhen, tested on Montgomery."""
    df = build_index()
    col = "sz_tb" if task == "mg_tb" else task
    out = {}
    rng = np.random.RandomState(seed)
    for part in ("train", "val", "test"):
        if task == "mg_tb" and part == "test":
            d, c = df[df.ds == "mg"], "mg_tb"
        else:
            d, c = df[df.split == part], col
        d = d[d[c].notna()]
        negs, poss = sorted(d[d[c] == 0]["name"]), sorted(d[d[c] == 1]["name"])
        if part == "train" and budget is not None:
            negs = list(rng.choice(negs, min(budget, len(negs)), replace=False))
            poss = list(rng.choice(poss, min(budget, len(poss)), replace=False))
        out[part] = (negs + poss, np.array([0] * len(negs) + [1] * len(poss)))
    return out


def _load_resized(path):
    with Image.open(path) as img:
        img = img.convert("L").resize((C.IMAGE_SIZE, C.IMAGE_SIZE), Image.Resampling.BILINEAR)
        return np.asarray(img, dtype=np.uint8)


def cached_images(names, workers=8):
    """uint8 array [N,128,128] for a list of names, cached on disk."""
    key = hashlib.md5("\n".join(names).encode()).hexdigest()[:12]
    f = C.CACHE_DIR / f"img_{len(names)}_{key}.npy"
    if f.exists():
        return np.load(f, mmap_mode="r")
    idx = image_index()
    paths = [idx[n] for n in names]
    print(f"Caching {len(paths)} images -> {f}", flush=True)
    tmp = f.with_suffix(".tmp.npy")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8,
                                    shape=(len(paths), C.IMAGE_SIZE, C.IMAGE_SIZE))
    with Pool(workers) as p:
        for i, a in enumerate(p.imap(_load_resized, paths, chunksize=16)):
            out[i] = a
    out.flush(); del out
    os.replace(tmp, f)
    return np.load(f, mmap_mode="r")


class ArrayDataset(torch.utils.data.Dataset):
    """Returns float [1,H,W] in [0,1] (optionally transformed) and label."""
    def __init__(self, arr, labels=None, transform=None):
        self.arr, self.labels, self.transform = arr, labels, transform

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, i):
        x = torch.from_numpy(np.array(self.arr[i], dtype=np.float32) / 255.0).unsqueeze(0)
        if self.transform is not None:
            x = self.transform(x)
        y = -1 if self.labels is None else int(self.labels[i])
        return x, y


# =====================================================================
# 2. SAE (identical architecture/param names to v1 -> v1 checkpoints load)
# =====================================================================

def encoder_block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 4, 2, 1), nn.BatchNorm2d(cout),
                         nn.LeakyReLU(0.1, inplace=True))


def decoder_block(cin, cout):
    return nn.Sequential(nn.ConvTranspose2d(cin, cout, 4, 2, 1), nn.BatchNorm2d(cout),
                         nn.LeakyReLU(0.1, inplace=True))


class SAE(nn.Module):
    def __init__(self, latent=C.LATENT_CHANNELS):
        super().__init__()
        self.enc1 = encoder_block(1, 32)
        self.enc2 = encoder_block(32, 64)
        self.enc3 = encoder_block(64, 128)
        self.enc4 = encoder_block(128, latent)
        self.dec4 = nn.Sequential(nn.Conv2d(latent, latent, 3, 1, 1),
                                  nn.BatchNorm2d(latent), nn.LeakyReLU(0.1, inplace=True))
        self.dec3 = decoder_block(latent, 128)
        self.dec2 = decoder_block(128, 64)
        self.dec1 = decoder_block(64, 32)
        self.output_layer = nn.ConvTranspose2d(32, 1, 4, 2, 1)

    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(e1); e3 = self.enc3(e2); e4 = self.enc4(e3)
        d4 = self.dec4(e4); d3 = self.dec3(d4); d2 = self.dec2(d3); d1 = self.dec1(d2)
        rec = torch.sigmoid(self.output_layer(d1))
        return rec, (e1, e2, e3, e4), (d1, d2, d3, d4)

    def encode(self, x, level):
        h = x
        for blk in (self.enc1, self.enc2, self.enc3, self.enc4)[:level]:
            h = blk(h)
        return h


LEVEL_SHAPE = {1: (32, 64), 2: (64, 32), 3: (128, 16), 4: (C.LATENT_CHANNELS, 8)}


def load_sae(path, device=DEVICE):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = SAE().to(device)
    m.load_state_dict(ck["state_dict"])
    return m.eval()


# =====================================================================
# 3. RECONSTRUCTION LOSSES (unchanged from v1 notebook)
# =====================================================================

def base_loss(x, rec, enc, dec):
    signal = F.mse_loss(rec, x)
    feat = torch.stack([F.mse_loss(e, d) for e, d in zip(enc, dec)]).mean()
    return signal + C.FEATURE_WEIGHT * feat, signal.detach(), feat.detach()


def cosine_loss(x, rec, eps=1e-8):
    return (1.0 - F.cosine_similarity(x.flatten(1), rec.flatten(1), dim=1, eps=eps)).mean()


def ssim_map(x, r, w=7):
    p = w // 2
    mx, mr = F.avg_pool2d(x, w, 1, p), F.avg_pool2d(r, w, 1, p)
    sx = (F.avg_pool2d(x * x, w, 1, p) - mx ** 2).clamp_min(0)
    sr = (F.avg_pool2d(r * r, w, 1, p) - mr ** 2).clamp_min(0)
    sxr = F.avg_pool2d(x * r, w, 1, p) - mx * mr
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * mx * mr + c1) * (2 * sxr + c2)) / \
        ((mx ** 2 + mr ** 2 + c1) * (sx + sr + c2)).clamp_min(1e-8)


def ssim_loss(x, rec, window_size=7):
    return 1.0 - ssim_map(x, rec, window_size).mean()


def nmi_loss(x, rec, bins=C.MI_BINS, samples=C.MI_SAMPLES, bw=C.MI_BANDWIDTH, eps=1e-8):
    xf, rf = x.flatten(1), rec.flatten(1)
    S = min(samples, xf.shape[1])
    idx = torch.randperm(xf.shape[1], device=x.device)[:S]
    xs, rs = xf[:, idx].unsqueeze(-1), rf[:, idx].unsqueeze(-1)
    c = torch.linspace(0, 1, bins, device=x.device, dtype=x.dtype).view(1, 1, bins)
    px = torch.exp(-0.5 * ((xs - c) / bw) ** 2); px = px / px.sum(-1, keepdim=True).clamp_min(eps)
    pr = torch.exp(-0.5 * ((rs - c) / bw) ** 2); pr = pr / pr.sum(-1, keepdim=True).clamp_min(eps)
    joint = torch.bmm(px.transpose(1, 2), pr) / float(S)
    joint = joint / joint.sum((1, 2), keepdim=True).clamp_min(eps)
    mx, mr = joint.sum(2, keepdim=True), joint.sum(1, keepdim=True)
    mi = (joint * (joint.clamp_min(eps).log() - (mx * mr).clamp_min(eps).log())).sum((1, 2))
    hx = -(mx.squeeze(-1) * mx.squeeze(-1).clamp_min(eps).log()).sum(1)
    hr = -(mr.squeeze(1) * mr.squeeze(1).clamp_min(eps).log()).sum(1)
    nmi = (2 * mi / (hx + hr).clamp_min(eps)).clamp(0, 1)
    return (1 - nmi).mean()


class EPILoss(nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        sx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3) / 8
        self.register_buffer("sx", sx)
        self.register_buffer("sy", sx.transpose(2, 3).contiguous())
        self.eps = eps

    def mag(self, im):
        return torch.sqrt(F.conv2d(im, self.sx, padding=1) ** 2 +
                          F.conv2d(im, self.sy, padding=1) ** 2 + self.eps)

    def forward(self, x, rec):
        a = self.mag(x).flatten(1); b = self.mag(rec).flatten(1)
        a = a - a.mean(1, keepdim=True); b = b - b.mean(1, keepdim=True)
        r = (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(self.eps)
        return (1 - r.clamp(-1, 1)).mean()


_epi = None


def branch_loss(name, x, rec):
    global _epi
    if name == "cosine":
        return cosine_loss(x, rec)
    if name == "ssim":
        return ssim_loss(x, rec)
    if name in ("nmi", "mi"):
        return nmi_loss(x, rec)
    if name == "epi":
        if _epi is None:
            _epi = EPILoss().to(x.device)
        return _epi(x, rec)
    raise ValueError(name)


def psnr(x, rec):
    mse = F.mse_loss(rec, x, reduction="none").flatten(1).mean(1)
    return (10 * torch.log10(1.0 / mse.clamp_min(1e-10)))


# =====================================================================
# 4. NEW REGULARISERS: linear CKA (diversity) and repulsion
# =====================================================================

def spatial_samples(f):
    """[B,C,H,W] -> [B*H*W, C]: every spatial position is one observation.
    With B=16 at level 3 this gives n=4096 >> p=128, so linear CKA is stable
    (image-level CKA with n=16 < p would be strongly biased upward)."""
    return f.permute(0, 2, 3, 1).reshape(-1, f.shape[1])


def linear_cka(X, Y, eps=1e-8):
    X = X - X.mean(0, keepdim=True)
    Y = Y - Y.mean(0, keepdim=True)
    xy = (X.t() @ Y).pow(2).sum()
    xx = (X.t() @ X).pow(2).sum().sqrt()
    yy = (Y.t() @ Y).pow(2).sum().sqrt()
    return xy / (xx * yy + eps)


class Repulsion(nn.Module):
    """
    Inter-image repulsion on GAP bottleneck codes.
    Codes are centred with a RUNNING mean (EMA), not the batch mean: with
    batch-centring sum_i z_i = 0, so the mean pairwise cosine is forced to
    ~ -1/(B-1) and a hinge on it is satisfied trivially.
    """
    def __init__(self, dim=C.LATENT_CHANNELS):
        super().__init__()
        self.register_buffer("mu", torch.zeros(dim))
        self.register_buffer("init", torch.zeros(()))

    def forward(self, e4):
        z = F.adaptive_avg_pool2d(e4, 1).flatten(1)
        with torch.no_grad():
            m = z.mean(0)
            if self.init.item() == 0:
                self.mu.copy_(m); self.init.fill_(1)
            else:
                self.mu.mul_(C.REP_EMA).add_((1 - C.REP_EMA) * m)
        z = F.normalize(z - self.mu, dim=1)
        B = z.shape[0]
        off = ~torch.eye(B, dtype=torch.bool, device=z.device)
        if C.REP_TYPE == "uniformity":     # Wang & Isola uniformity
            d2 = torch.cdist(z, z).pow(2)[off]
            return torch.log(torch.exp(-C.REP_T * d2).mean())
        cos = (z @ z.t())[off]             # hinge
        return F.relu(cos - C.REP_MARGIN).mean()


# =====================================================================
# 5. FEATURE BANK + VIEW OPERATOR
# =====================================================================

def bank_paths(tag):
    """Ordered list of (name, checkpoint) for a bank tag. Base is always first."""
    if tag == "v1orig":   # original leaky v1 checkpoints -- for reference only
        return [("base", C.V1_DIR / "base_sae_mse_plus_feature.pt"),
                ("cosine", C.V1_DIR / "sae_cosine_branch.pt"),
                ("ssim", C.V1_DIR / "sae_ssim_branch.pt"),
                ("nmi", C.V1_DIR / "sae_mi_branch.pt"),
                ("epi", C.V1_DIR / "sae_epi_branch.pt")]
    d = C.BANKS_DIR / tag
    if (d / "members.json").exists():      # v5+: the bank lists its own members
        mem = json.load(open(d / "members.json"))["members"]
        return [("base", C.BANKS_DIR / "base_sae.pt")] + \
               [(b, d / f"sae_{b}.pt") for b in mem if b != "base"]
    return [("base", C.BANKS_DIR / "base_sae.pt")] + \
           [(b, d / f"sae_{b}.pt") for b in C.BRANCHES]


class FeatureBank(nn.Module):
    """Frozen encoders. Produces per-branch level-L features standardised
    with channel statistics of the BASE encoder (same affine map for all
    members, so branch differences are preserved)."""

    def __init__(self, tag, level=C.FEATURE_LEVEL, exclude=(), device=DEVICE):
        super().__init__()
        self.tag, self.level = tag, level
        pairs = [(n, p) for n, p in bank_paths(tag) if n not in exclude]
        self.names = [n for n, _ in pairs]
        self.encoders = nn.ModuleList()
        for _, p in pairs:
            m = load_sae(p, device)
            enc = nn.Sequential(*[m.enc1, m.enc2, m.enc3, m.enc4][:level]).eval()
            for q in enc.parameters():
                q.requires_grad_(False)
            self.encoders.append(enc)
        self.register_buffer("mean", torch.zeros(1, LEVEL_SHAPE[level][0], 1, 1))
        self.register_buffer("std", torch.ones(1, LEVEL_SHAPE[level][0], 1, 1))
        self.to(device)

    @torch.no_grad()
    def fit_stats(self, loader, n_batches=32):
        s, s2, n = 0, 0, 0
        for i, (x, _) in enumerate(loader):
            if i >= n_batches:
                break
            f = self.encoders[0](x.to(self.mean.device))   # base encoder
            s = s + f.sum((0, 2, 3)); s2 = s2 + (f ** 2).sum((0, 2, 3))
            n += f.shape[0] * f.shape[2] * f.shape[3]
        m = s / n
        self.mean.copy_(m.view(1, -1, 1, 1))
        self.std.copy_((s2 / n - m ** 2).clamp_min(1e-8).sqrt().view(1, -1, 1, 1))

    def train(self, mode=True):   # encoders stay in eval (frozen BN stats)
        super().train(mode)
        self.encoders.eval()
        return self

    @torch.no_grad()
    def feats(self, x):
        """[K,B,C,H,W]"""
        return torch.stack([(e(x) - self.mean) / self.std for e in self.encoders])

    @torch.no_grad()
    def stem(self, x, mode=C.TEST_STEM):
        """Deterministic test-time input. 'mean' = E over the uniform
        mixture, i.e. the expectation of the training view distribution."""
        if mode == "base":
            return (self.encoders[0](x) - self.mean) / self.std
        return self.feats(x).mean(0)

    @torch.no_grad()
    def views(self, x, n_views=2, alpha=C.MIX_ALPHA, channel_drop=C.CHANNEL_DROP):
        Fk = self.feats(x)                        # [K,B,C,H,W]
        K, B = Fk.shape[:2]
        out = []
        if not alpha:                             # v1-style: two distinct branches
            perm = torch.stack([torch.randperm(K, device=x.device) for _ in range(B)])
            for v in range(n_views):
                k = perm[:, v % K]
                out.append(Fk[k, torch.arange(B, device=x.device)])
        else:                                     # within-image Dirichlet mixing
            dist = torch.distributions.Dirichlet(torch.full((K,), float(alpha), device=x.device))
            for _ in range(n_views):
                w = dist.sample((B,)).t()         # [K,B]
                out.append((w[:, :, None, None, None] * Fk).sum(0))
        if channel_drop > 0:
            out = [v * (torch.rand(B, v.shape[1], 1, 1, device=v.device) > channel_drop).float()
                   / (1 - channel_drop) for v in out]
        return out


def feature_crop(f, scale, out_size):
    """Random square spatial crop of a feature map batch, resized to out_size."""
    B, Cc, H, W = f.shape
    s = random.uniform(*scale)
    h = max(2, int(round(H * s ** 0.5)))
    i = random.randint(0, H - h); j = random.randint(0, W - h)
    return F.interpolate(f[:, :, i:i + h, j:j + h], size=(out_size, out_size),
                         mode="bilinear", align_corners=False)


# ====================================================================== v3 view operators
def feature_rrc(f, scale=(0.4, 1.0), ratio=(3 / 4, 4 / 3), out_size=None):
    """Per-sample random resized crop of feature maps (no flips), via roi_align.
    Geometric augmentation in feature space: the radiograph itself is untouched."""
    from torchvision.ops import roi_align
    B, Cc, H, W = f.shape
    out_size = out_size or H
    area = torch.empty(B, device=f.device).uniform_(*scale) * H * W
    logr = torch.empty(B, device=f.device).uniform_(math.log(ratio[0]), math.log(ratio[1]))
    r = torch.exp(logr)
    w = torch.sqrt(area * r).clamp(2, W); h = torch.sqrt(area / r).clamp(2, H)
    x0 = torch.rand(B, device=f.device) * (W - w); y0 = torch.rand(B, device=f.device) * (H - h)
    boxes = torch.stack([torch.arange(B, device=f.device, dtype=f.dtype),
                         x0, y0, x0 + w, y0 + h], 1).to(f.dtype)
    return roi_align(f, boxes, output_size=(out_size, out_size), spatial_scale=1.0,
                     sampling_ratio=2, aligned=True)


@torch.no_grad()
def spatial_mix_views(bank, x, n_views=2, alpha=0.5, grid=4):
    """Region-level branch mixing: a Dirichlet weight vector is drawn on a coarse
    grid x grid lattice and bilinearly upsampled, so different anatomical regions
    of the SAME image are rendered by different mixtures of bank members."""
    Fk = bank.feats(x)                                   # [K,B,C,H,W]
    K, B, Cc, H, W = Fk.shape
    dist = torch.distributions.Dirichlet(torch.full((K,), float(alpha), device=x.device))
    out = []
    for _ in range(n_views):
        w = dist.sample((B, grid, grid)).permute(0, 3, 1, 2)          # [B,K,g,g]
        w = F.interpolate(w, size=(H, W), mode="bilinear", align_corners=False)
        w = w / w.sum(1, keepdim=True)
        out.append((w.permute(1, 0, 2, 3).unsqueeze(2) * Fk).sum(0))  # [B,C,H,W]
    return out


@torch.no_grad()
def anchored_mix_view(bank, x, beta_max=0.5, grid=4, p=1.0, alpha=0.5):
    """v4: base-anchored feature perturbation.  v = F_base + beta * (M - F_base), where M is a
    region-level Dirichlet mixture of all members and beta ~ U(0, beta_max) per image. With
    probability 1-p the view is left as F_base. Keeps views close to the test-time input
    distribution (pure base features) while adding branch-specific variation."""
    Fk = bank.feats(x)                                   # [K,B,C,H,W]; Fk[0] = base
    K, B, Cc, H, W = Fk.shape
    dist = torch.distributions.Dirichlet(torch.full((K,), float(alpha), device=x.device))
    w = dist.sample((B, grid, grid)).permute(0, 3, 1, 2)
    w = F.interpolate(w, size=(H, W), mode="bilinear", align_corners=False)
    w = w / w.sum(1, keepdim=True)
    M = (w.permute(1, 0, 2, 3).unsqueeze(2) * Fk).sum(0)
    beta = torch.rand(B, 1, 1, 1, device=x.device) * beta_max
    beta = beta * (torch.rand(B, 1, 1, 1, device=x.device) < p).float()
    return Fk[0] + beta * (M - Fk[0])



# ====================================================================== v5: fused multi-branch input
class FusedBank(nn.Module):
    """Frozen bank whose members' level-L features are CONCATENATED along channels.
    Each member is standardised with its OWN channel statistics (v5 members encode
    different content, so a shared affine map is no longer appropriate).
    Branch dropout (training only) zeroes whole non-base members per sample so the
    backbone cannot rely on any single branch; the base member is never dropped."""

    def __init__(self, tag, level=C.FEATURE_LEVEL, device=DEVICE):
        super().__init__()
        self.tag, self.level = tag, level
        pairs = bank_paths(tag)
        self.names = [n for n, _ in pairs]
        self.encoders = nn.ModuleList()
        for _, p in pairs:
            m = load_sae(p, device)
            enc = nn.Sequential(*[m.enc1, m.enc2, m.enc3, m.enc4][:level]).eval()
            for q in enc.parameters():
                q.requires_grad_(False)
            self.encoders.append(enc)
        K, Cc = len(pairs), LEVEL_SHAPE[level][0]
        self.register_buffer("mean", torch.zeros(K, 1, Cc, 1, 1))
        self.register_buffer("std", torch.ones(K, 1, Cc, 1, 1))
        self.out_channels = K * Cc
        self.to(device)

    def train(self, mode=True):
        super().train(mode)
        self.encoders.eval()
        return self

    @torch.no_grad()
    def fit_stats(self, loader, n_batches=32):
        acc = [[0, 0, 0] for _ in self.encoders]
        for i, (x, _) in enumerate(loader):
            if i >= n_batches:
                break
            x = x.to(self.mean.device)
            for k, e in enumerate(self.encoders):
                f = e(x)
                acc[k][0] = acc[k][0] + f.sum((0, 2, 3)); acc[k][1] = acc[k][1] + (f ** 2).sum((0, 2, 3))
                acc[k][2] += f.shape[0] * f.shape[2] * f.shape[3]
        for k, (s1, s2, n) in enumerate(acc):
            m = s1 / n
            self.mean[k].copy_(m.view(1, -1, 1, 1))
            self.std[k].copy_((s2 / n - m ** 2).clamp_min(1e-8).sqrt().view(1, -1, 1, 1))

    @torch.no_grad()
    def feats(self, x):
        return torch.stack([e(x) for e in self.encoders])                 # [K,B,C,H,W]

    @torch.no_grad()
    def fused(self, x, drop=0.0, keep_only=None):
        Fk = (self.feats(x) - self.mean) / self.std
        K, B = Fk.shape[:2]
        if keep_only is not None:                                          # ablation: subset of members
            mask = torch.zeros(K, B, device=x.device)
            mask[list(keep_only)] = 1
            Fk = Fk * mask[:, :, None, None, None]
        elif drop > 0:
            keep = (torch.rand(K, B, device=x.device) >= drop).float()
            keep[0] = 1.0                                                  # never drop the base member
            Fk = Fk * keep[:, :, None, None, None] / (1 - drop * (K - 1) / K)
        return Fk.permute(1, 0, 2, 3, 4).reshape(B, -1, *Fk.shape[-2:])   # [B, K*C, H, W]

    @torch.no_grad()
    def member_view(self, x, idx):
        """Standardised level-L features of member idx[b] for every sample b. idx: LongTensor[B]."""
        Fk = (self.feats(x) - self.mean) / self.std                       # [K,B,C,H,W]
        return Fk[idx, torch.arange(x.shape[0], device=x.device)]

    @torch.no_grad()
    def all_members(self, x):
        return list((self.feats(x) - self.mean) / self.std)

    def stem(self, x, mode="fused"):
        if mode == "fused":
            return self.fused(x)
        if mode == "base":
            return ((self.feats(x) - self.mean) / self.std)[0]
        raise ValueError(mode)
