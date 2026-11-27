"""
Self-supervised pretraining: 5 frameworks x view conditions.

Every condition shares the same frozen input pipeline at test time
(image -> frozen clean base encoder, level-L features -> backbone), so the
ONLY thing that differs between conditions is how positive views are made:

  standard   natural-image aug on the image   -> base encoder
  safe       clinically safe aug on the image  -> base encoder
  none       identical views (x, x)            -> base encoder
  <bank>     feature-space views from bank <bank>, e.g. v2, v1clean, abl_div0
  <bank>+safe  hybrid: safe image aug, then feature-space view (ablation)

--stem pixel trains a ResNet-18 directly on pixels (image conditions only)
as an external reference.

Example:  python pretrain_ssl.py --method simclr --condition v2 --seed 0
"""
import argparse
from cacl import CACLViews, KnowHead, DenseHead, cacl_loss
from feataug import devries_views, mochi_ntxent
import copy
import csv
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F_
import torchvision
import torchvision.transforms.functional as TF
from torchvision.transforms import RandomResizedCrop as RRC1
from torchvision.transforms import v2 as T

from lightly.loss import (BarlowTwinsLoss, DINOLoss, NegativeCosineSimilarity,
                          NTXentLoss, VICRegLoss)
from lightly.models.modules import (BarlowTwinsProjectionHead, BYOLPredictionHead,
                                    BYOLProjectionHead, DINOProjectionHead,
                                    MoCoProjectionHead, SimCLRProjectionHead,
                                    SimSiamPredictionHead, SimSiamProjectionHead)
from lightly.models.utils import deactivate_requires_grad, update_momentum
from lightly.utils.scheduler import cosine_schedule

import config as C
from common import (DEVICE, LEVEL_SHAPE, ArrayDataset, FeatureBank, FusedBank, cached_images,
                    feature_crop, feature_rrc, get_splits, seed_everything,
                    spatial_mix_views, anchored_mix_view)
METHODS = ["simclr", "moco", "byol", "barlow", "dino", "vicreg", "simsiam"]
V3 = {"grid": 4, "crop": (0.4, 1.0), "local_crop": (0.1, 0.4)}   # v3 view operator

IMAGE_CONDS = {"standard", "moderate", "safe", "none", "enh",
               "standard-noflip", "standard-nojit", "standard-nocrop", "standard-noblur"}
AMP = True   # bf16 autocast for backbone+heads; losses computed in fp32


# ====================================================================== backbones
class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(cout)
        self.sc = nn.Identity() if (stride == 1 and cin == cout) else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        h = torch.relu(self.b1(self.c1(x)))
        return torch.relu(self.b2(self.c2(h)) + self.sc(x))


class FeatureResNet(nn.Module):
    """ResNet-style backbone on SAE feature maps (level 3: 128x16x16).
    Global average pooling at the end -> works for any crop size."""
    def __init__(self, in_ch, width=256, out=C.EMBED_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, width, 3, 1, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU(inplace=True),
            BasicBlock(width, width), BasicBlock(width, width),
            BasicBlock(width, out, stride=2), BasicBlock(out, out),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, x):
        return self.net(x)


def pixel_resnet18():
    m = torchvision.models.resnet18(weights=None)
    m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
    m.fc = nn.Identity()
    return m


# ====================================================================== image augmentations
class Gamma:
    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi

    def __call__(self, x):
        g = torch.empty(1).uniform_(self.lo, self.hi).item()
        return x.clamp(0, 1) ** g


def image_transform(kind, size, scale):
    if kind.startswith("standard-no"):     # L3 recipe with exactly one operation removed
        drop = kind.split("-no")[1]
        ops = {"crop": T.RandomResizedCrop(size, scale=scale, antialias=True),
               "flip": T.RandomHorizontalFlip(),
               "jit": T.RandomApply([T.ColorJitter(brightness=0.8, contrast=0.8)], p=0.8),
               "blur": T.RandomApply([T.GaussianBlur(9, sigma=(0.1, 2.0))], p=0.5)}
        if drop == "crop":
            ops["crop"] = T.Resize(size, antialias=True)
        else:
            ops.pop(drop)
        return T.Compose(list(ops.values()))
    if kind == "standard":   # SimCLR-style natural-image recipe adapted to greyscale
        return T.Compose([
            T.RandomResizedCrop(size, scale=scale, antialias=True),
            T.RandomHorizontalFlip(),
            T.RandomApply([T.ColorJitter(brightness=0.8, contrast=0.8)], p=0.8),
            T.RandomApply([T.GaussianBlur(9, sigma=(0.1, 2.0))], p=0.5)])
    if kind == "moderate":   # L2: plausible geometry + flip + mild intensity jitter + mild blur
        return T.Compose([
            T.RandomRotation(20),
            T.RandomResizedCrop(size, scale=scale, ratio=(3 / 4, 4 / 3), antialias=True),
            T.RandomHorizontalFlip(),
            T.RandomApply([T.ColorJitter(brightness=0.4, contrast=0.4)], p=0.8),
            T.RandomApply([T.GaussianBlur(9, sigma=(0.1, 1.0))], p=0.3)])
    if kind == "safe":       # no flips, +-10 deg, crop 0.8-1.0, gamma 0.9-1.1
        return T.Compose([
            T.RandomRotation(10),
            T.RandomResizedCrop(size, scale=scale, ratio=(0.9, 1.1), antialias=True),
            Gamma(0.9, 1.1)])
    if kind == "none":
        return T.Resize(size, antialias=True) if size != C.IMAGE_SIZE else nn.Identity()
    raise ValueError(kind)


class Enhance:
    """One clinically valid, laterality-preserving intensity enhancement, chosen at random per call."""
    def __call__(self, x):
        import cv2
        import numpy as np
        k = int(torch.randint(0, 3, (1,)))
        if k == 0:                                             # gamma correction
            g = math.exp(torch.empty(1).uniform_(math.log(0.7), math.log(1.4)).item())
            return x.clamp(0, 1) ** g
        a = (x[0].clamp(0, 1).numpy() * 255).astype(np.uint8)
        if k == 1:                                             # CLAHE
            clip = float(torch.empty(1).uniform_(1.0, 3.0))
            a = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(a)
            return torch.from_numpy(a.astype(np.float32) / 255).unsqueeze(0)
        sig = float(torch.empty(1).uniform_(1.0, 2.0)); amt = float(torch.empty(1).uniform_(0.5, 1.5))
        b = cv2.GaussianBlur(a.astype(np.float32), (0, 0), sig)   # unsharp masking
        u = np.clip(a + amt * (a - b), 0, 255) / 255
        return torch.from_numpy(u.astype(np.float32)).unsqueeze(0)


class EnhanceViews:
    """Two global views with SHARED geometry (spatially aligned) and independent enhancements;
    DINO additionally gets four independent local views."""
    def __init__(self, method, size=C.IMAGE_SIZE):
        self.geo = T.Compose([T.RandomRotation(10),
                              T.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True)])
        self.enh = Enhance()
        self.loc = (T.Compose([T.RandomRotation(10), T.RandomResizedCrop(size // 2, scale=C.FEAT_LOCAL_CROP,
                                                                         ratio=(0.9, 1.1), antialias=True)])
                    if method == "dino" else None)

    def __call__(self, x):
        g = self.geo(x)
        v = [self.enh(g), self.enh(g)]
        if self.loc is not None:
            v += [self.enh(self.loc(x)) for _ in range(4)]
        return v


def agreement_suppress(f1, f2, beta_max=0.5, w=3):
    """Attenuate, in one randomly chosen view per sample, the windows where the two aligned views agree most.
    a(p) = mean over a w x w window of the channel cosine between f1 and f2; windows above the per-sample
    median are scaled by 1 - beta * s(p), s in [0,1] rising to 1 at the most-agreeing window."""
    c = torch.nn.functional.cosine_similarity(f1, f2, dim=1, eps=1e-6).unsqueeze(1)      # [B,1,H,W]
    a = torch.nn.functional.avg_pool2d(c, w, 1, w // 2, count_include_pad=False)
    flat = a.flatten(1)
    med = flat.median(1).values.view(-1, 1, 1, 1); mx = flat.max(1).values.view(-1, 1, 1, 1)
    sc = ((a - med) / (mx - med).clamp_min(1e-6)).clamp(0, 1)
    beta = torch.rand(f1.shape[0], 1, 1, 1, device=f1.device) * beta_max
    m = 1 - beta * sc
    pick = (torch.rand(f1.shape[0], 1, 1, 1, device=f1.device) < 0.5).float()
    return f1 * (pick * m + 1 - pick), f2 * ((1 - pick) * m + pick)


class TAViews:
    """Transform-aware views. Each global view: rotation, random resized crop, horizontal flip, gamma.
    Returns [view_1, view_2, (4 DINO locals), params_1, params_2]; params are normalised to [-1, 1]
    (flip in {0, 1}) in the order rot, crop area, crop cx, crop cy, gamma, flip."""
    def __init__(self, method, size=C.IMAGE_SIZE, rot=20.0, scale=(0.2, 1.0), gamma=(0.7, 1.4), pflip=0.5,
                 kind="tav"):
        self.size, self.rot, self.scale, self.pflip, self.kind = size, rot, scale, pflip, kind
        if kind == "std":
            self.rot = 0.0
        self.lg = (math.log(gamma[0]), math.log(gamma[1]))
        self.dino = method == "dino"

    def one(self, x, size, scale):
        th = float(torch.empty(1).uniform_(-self.rot, self.rot)) if self.rot > 0 else 0.0
        if th != 0.0:
            x = TF.rotate(x, th)
        H, W = x.shape[-2:]
        i, j, h, w = RRC1.get_params(x, scale, (3 / 4, 4 / 3))
        x = TF.resized_crop(x, i, j, h, w, [size, size], antialias=True)
        f = float(torch.rand(1) < self.pflip)
        if f:
            x = TF.hflip(x)
        if self.kind == "std":                       # brightness/contrast jitter (p=0.8), blur (p=0.5)
            lb = lc = 0.0
            if float(torch.rand(1)) < 0.8:
                lb = float(torch.empty(1).uniform_(math.log(0.2), math.log(1.8)))
                lc = float(torch.empty(1).uniform_(math.log(0.2), math.log(1.8)))
                x = TF.adjust_brightness(x, math.exp(lb))
                x = TF.adjust_contrast(x, math.exp(lc))
            sg = -1.0
            if float(torch.rand(1)) < 0.5:
                sig = float(torch.empty(1).uniform_(0.1, 2.0))
                x = TF.gaussian_blur(x, [9, 9], [sig, sig])
                sg = (sig - 1.05) / 0.95
            ph = [lb / math.log(1.8), lc / math.log(1.8), sg]
        else:
            lg = float(torch.empty(1).uniform_(*self.lg))
            x = x.clamp(0, 1) ** math.exp(lg)
            ph = [(2 * lg - self.lg[0] - self.lg[1]) / (self.lg[1] - self.lg[0]), 0.0, 0.0]
        area = h * w / (H * W)
        prm = torch.tensor([th / self.rot if self.rot > 0 else 0.0,
                            2 * (area - scale[0]) / (scale[1] - scale[0]) - 1,
                            2 * (j + w / 2) / W - 1, 2 * (i + h / 2) / H - 1, *ph, f])
        return x, prm

    def __call__(self, x):
        (a, pa), (b, pb) = self.one(x, self.size, self.scale), self.one(x, self.size, self.scale)
        v = [a, b]
        if self.dino:
            v += [self.one(x, self.size // 2, (0.05, 0.4))[0] for _ in range(4)]
        return v + [pa, pb]


def mix_with_weights(bank, x, alpha=0.5, grid=4):
    """Region-level member mixing (as spatial_mix_views) that also returns the grid weights [B,K,g,g]."""
    Fk = bank.feats(x)
    K, B, Cc, H, W = Fk.shape
    wg = torch.distributions.Dirichlet(torch.full((K,), float(alpha), device=x.device)).sample(
        (B, grid, grid)).permute(0, 3, 1, 2)
    w = F_.interpolate(wg, size=(H, W), mode="bilinear", align_corners=False)
    w = w / w.sum(1, keepdim=True)
    return (w.permute(1, 0, 2, 3).unsqueeze(2) * Fk).sum(0), wg


class AuxHead(nn.Module):
    """Predicts each view's own transformation from the backbone's last feature map."""
    def __init__(self, D, K, grid=4):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(D, 512), nn.ReLU(inplace=True), nn.Linear(512, 8))
        self.reg = nn.Conv2d(D, K, 1)
        self.grid = grid

    def forward(self, fm):
        o = self.mlp(fm.mean((2, 3)))
        return o[:, :7], o[:, 7], self.reg(F_.adaptive_avg_pool2d(fm, self.grid))


AUX_IDX = {"rot": [0], "crop": [1, 2, 3], "gamma": [4, 5, 6]}


def aux_loss(head, fms, targets, parts):
    """fms: captured feature maps of the online backbone (first = view 1, second = view 2)."""
    tot, logs = 0.0, {}
    for fm, (prm, wg) in zip(fms[:2], targets):
        reg, flip, br = head(fm.float())
        for k, idx in AUX_IDX.items():
            if k in parts:
                l = F_.mse_loss(reg[:, idx], prm[:, idx]); tot = tot + l; logs[k] = logs.get(k, 0) + l.item()
        if "flip" in parts:
            l = F_.binary_cross_entropy_with_logits(flip, prm[:, 7]); tot = tot + l
            logs["flip"] = logs.get("flip", 0) + l.item()
        if "branch" in parts:
            l = -(wg * F_.log_softmax(br, 1)).sum(1).mean(); tot = tot + l
            logs["branch"] = logs.get("branch", 0) + l.item()
    return tot, logs


class MultiView:
    def __init__(self, tfs):
        self.tfs = tfs

    def __call__(self, x):
        return [t(x) for t in self.tfs]


def build_image_views(kind, method):
    if kind == "enh":
        return EnhanceViews(method)
    g_scale = {"standard": (0.2, 1.0), "moderate": (0.4, 1.0)}.get(
        "standard" if kind.startswith("standard-no") else kind, (0.8, 1.0))
    g = image_transform(kind, C.IMAGE_SIZE, g_scale)
    tfs = [g, g]
    if method == "dino" and kind != "none":
        l_scale = (0.05, 0.4) if kind in ("standard", "moderate") else C.FEAT_LOCAL_CROP
        tfs += [image_transform(kind, C.IMAGE_SIZE // 2, l_scale)] * 4
    return MultiView(tfs)


# ====================================================================== methods
class SSL(nn.Module):
    def __init__(self, method, backbone, max_epochs):
        super().__init__()
        self.method, self.backbone, self.max_epochs = method, backbone, max_epochs
        D = C.EMBED_DIM
        if method == "simclr":
            self.head = SimCLRProjectionHead(D, 512, 128)
            self.crit = NTXentLoss(temperature=0.2)
        elif method == "moco":
            self.head = MoCoProjectionHead(D, 512, 128)
            try:
                self.crit = NTXentLoss(temperature=0.2, memory_bank_size=(4096, 128))
            except (TypeError, ValueError):
                self.crit = NTXentLoss(temperature=0.2, memory_bank_size=4096)
        elif method == "byol":
            self.head = BYOLProjectionHead(D, 1024, 256)
            self.pred = BYOLPredictionHead(256, 1024, 256)
            self.crit = NegativeCosineSimilarity()
        elif method == "barlow":
            self.head = BarlowTwinsProjectionHead(D, 2048, 2048)
            self.crit = BarlowTwinsLoss()
        elif method == "vicreg":
            self.head = BarlowTwinsProjectionHead(D, 2048, 2048)
            self.crit = VICRegLoss()
        elif method == "simsiam":
            self.head = SimSiamProjectionHead(D, 2048, 2048)
            self.pred = SimSiamPredictionHead(2048, 512, 2048)
            self.crit = NegativeCosineSimilarity()
        elif method == "dino":
            self.head = DINOProjectionHead(D, 512, 64, 2048, freeze_last_layer=1)
            self.crit = DINOLoss(output_dim=2048, warmup_teacher_temp_epochs=5)
        else:
            raise ValueError(method)
        if method in ("moco", "byol", "dino"):
            self.bb_m = copy.deepcopy(backbone)
            if method == "dino":   # weight-norm layers cannot be deep-copied
                self.head_m = DINOProjectionHead(D, 512, 64, 2048)
                self.head_m.load_state_dict(self.head.state_dict())
            else:
                self.head_m = copy.deepcopy(self.head)
            deactivate_requires_grad(self.bb_m); deactivate_requires_grad(self.head_m)

    def z(self, v, momentum=False):
        bb, hd = (self.bb_m, self.head_m) if momentum else (self.backbone, self.head)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
            out = hd(bb(v))
        return out.float()

    def loss(self, views, step, max_steps, epoch):
        m = self.method
        if m in ("moco", "byol", "dino"):
            mom = cosine_schedule(step, max_steps, 0.996, 1.0)
            update_momentum(self.backbone, self.bb_m, mom)
            update_momentum(self.head, self.head_m, mom)
        if m in ("simclr", "barlow", "vicreg"):
            return self.crit(self.z(views[0]), self.z(views[1]))
        if m == "moco":
            q = self.z(views[0])
            with torch.no_grad():
                k = self.z(views[1], momentum=True)
            return self.crit(q, k)
        if m == "byol":
            p0 = self.pred(self.z(views[0])); p1 = self.pred(self.z(views[1]))
            with torch.no_grad():
                z0 = self.z(views[0], True); z1 = self.z(views[1], True)
            return 0.5 * (self.crit(p0, z1) + self.crit(p1, z0))
        if m == "simsiam":                       # symmetric, stop-gradient on z
            z0, z1 = self.z(views[0]), self.z(views[1])
            p0, p1 = self.pred(z0), self.pred(z1)
            return 0.5 * (self.crit(p0, z1.detach()) + self.crit(p1, z0.detach()))
        if m == "dino":
            with torch.no_grad():
                t_out = [self.z(v, True) for v in views[:2]]
            s_out = [self.z(v) for v in views]
            return self.crit(t_out, s_out, epoch=epoch)

    def after_backward(self, epoch):
        if self.method == "dino":
            self.head.cancel_last_layer_gradients(current_epoch=epoch)


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--condition", required=True,
                    help="standard | safe | none | <bank tag> | <bank tag>+safe")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=C.SSL_EPOCHS)
    ap.add_argument("--level", type=int, default=C.FEATURE_LEVEL)
    ap.add_argument("--stem", default="sae", choices=["sae", "pixel"])
    ap.add_argument("--mix-alpha", type=float, default=C.MIX_ALPHA, help="0 = no mixing")
    ap.add_argument("--channel-drop", type=float, default=C.CHANNEL_DROP)
    ap.add_argument("--exclude", default="", help="comma list of branches to drop (leave-one-out)")
    ap.add_argument("--name", default=None, help="override run name")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--beta-max", type=float, default=0.5, help="v4: max interpolation toward the bank mixture")
    ap.add_argument("--bank-p", type=float, default=1.0, help="v4: probability a view is perturbed")
    ap.add_argument("--cacl-parts", default="know,correct,discount",
                    help="cacl-L2/cacl-L3: subset of know,correct,discount (none = plain)")
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: stop after N steps")
    ap.add_argument("--bank", default="", help="bank tag for v3/v4 operators (default v2)")
    ap.add_argument("--supp-beta", type=float, default=0.5, help="eas: max attenuation of agreeing windows")
    ap.add_argument("--supp-window", type=int, default=3, help="eas: agreement window (feature cells)")
    ap.add_argument("--aux", default="rot,crop,gamma,flip,branch",
                    help="tav: comma list of predicted transforms, or 'none'")
    ap.add_argument("--tav-views", default="tav", choices=["tav", "std"],
                    help="tav: rotation/crop/flip/gamma views; std: views matched to the standard recipe")
    ap.add_argument("--tav-pflip", type=float, default=0.5, help="tav: horizontal flip probability")
    ap.add_argument("--aux-w", type=float, default=0.5, help="tav: weight of the auxiliary loss")
    ap.add_argument("--branch-drop", type=float, default=0.5,
                    help="v5: per-sample probability of hiding each non-base branch in a view")
    a = ap.parse_args()
    global AMP
    AMP = not a.no_amp
    seed_everything(a.seed)

    cond = a.condition
    cacl_lv = cond.split("-")[1] if cond.startswith("cacl-") else None
    cparts = set() if a.cacl_parts == "none" else set(a.cacl_parts.split(","))
    fa = cond if cond in ("fa-devries", "fa-mochi") else None    # L0 feature-augmentation comparators
    image_cond = cond in IMAGE_CONDS or cacl_lv is not None or fa is not None
    hybrid = cond.endswith("+safe")
    v3 = cond.split("+")[0] == "v3"
    v4 = cond.split("+")[0] == "v4"              # v4 = safe image aug + base-anchored bank perturbation
    v5 = cond.split("+")[0].startswith("v5")      # v5 = safe image aug + fused multi-branch features
    cmv = cond.startswith("cmv")                  # cross-member views: cmv-<bank>, e.g. cmv-v5
    if cmv:
        v5 = False
    if v4 or v5 or cmv:
        hybrid = True              # v3 = v2 bank + region mixing + feature crops
    bank_tag = ("v2" if (v3 or v4) else cond.replace("+safe", "")) if not image_cond else "v2"
    eas = cond == "eas"
    tav = cond == "tav"
    if eas or tav:
        bank_tag = "v2"
    parts = set() if a.aux == "none" else set(a.aux.split(","))
    if a.bank:                                  # override the bank used by the view operator
        bank_tag = a.bank
    if v5:
        bank_tag = cond.split("+")[0]
    if cmv:
        bank_tag = cond.split("-", 1)[1]
    if a.stem == "pixel" and not image_cond:
        raise SystemExit("--stem pixel only valid for image conditions")

    run = a.name or f"{a.method}_{cond}_L{a.level}_{a.stem}" + \
        (f"_mix{a.mix_alpha}" if a.mix_alpha != C.MIX_ALPHA else "") + \
        (f"_ex-{a.exclude}" if a.exclude else "") + \
        (f"_bd{a.branch_drop}" if v5 and a.branch_drop != 0.5 else "") + f"_s{a.seed}"
    print("RUN", run)

    pool = cached_images(get_splits()["pool"])
    if cacl_lv:
        tf = CACLViews(cacl_lv)
    elif tav:
        tf = TAViews(a.method, kind=a.tav_views, pflip=a.tav_pflip)
    elif eas:
        tf = EnhanceViews(a.method)
    elif image_cond or hybrid:
        tf = build_image_views("safe" if hybrid else ("none" if fa else cond), a.method)
    else:
        tf = None
    loader = torch.utils.data.DataLoader(
        ArrayDataset(pool, transform=tf), batch_size=C.SSL_BATCH, shuffle=True, drop_last=True,
        num_workers=C.NUM_WORKERS, pin_memory=True, persistent_workers=C.NUM_WORKERS > 0)

    # Frozen encoders. For image conditions only the clean base is needed.
    exclude = tuple(C.BRANCHES) if image_cond else tuple(x for x in a.exclude.split(",") if x)
    bank = None
    if a.stem == "sae":
        bank = FusedBank(bank_tag, level=a.level) if (v5 or cmv) else \
            FeatureBank(bank_tag, level=a.level, exclude=exclude)
        stat_loader = torch.utils.data.DataLoader(ArrayDataset(pool), batch_size=64, shuffle=True)
        bank.fit_stats(stat_loader)
        print("bank members:", bank.names)

    in_ch = bank.out_channels if v5 else LEVEL_SHAPE[a.level][0]
    fsize = LEVEL_SHAPE[a.level][1]
    backbone = pixel_resnet18() if a.stem == "pixel" else FeatureResNet(in_ch)
    model = SSL(a.method, backbone, a.epochs).to(DEVICE)
    captured, tav_targets = [], []
    if tav and parts:
        model.aux = AuxHead(C.EMBED_DIM, len(bank.names), V3["grid"]).to(DEVICE)
        # hook on the ONLINE backbone's last residual block (momentum copies were made before this)
        backbone.net[-3].register_forward_hook(lambda m, i, o: captured.append(o))
    if cacl_lv:
        model.know = KnowHead(C.EMBED_DIM).to(DEVICE)
        model.dense = DenseHead(C.EMBED_DIM).to(DEVICE)
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad],
                            lr=C.SSL_LR, weight_decay=C.SSL_WD)
    steps_per_epoch = len(loader)
    max_steps = a.epochs * steps_per_epoch
    warm = 10 * steps_per_epoch

    def make_views(batch):
        if cacl_lv:                             # [v1, v2, id1, id2, t1, t2]
            stems = [bank.stem(v.to(DEVICE, non_blocking=True), "base") for v in batch[:2]]
            return stems, [q.to(DEVICE, non_blocking=True) for q in batch[2:4]], \
                [q.to(DEVICE, non_blocking=True).float() for q in batch[4:6]]
        if image_cond:                           # list of image views
            ims = [v.to(DEVICE, non_blocking=True) for v in batch] if isinstance(batch, list) \
                else [batch.to(DEVICE)] * 2
            if a.stem == "pixel":
                return ims
            if fa:                               # L0: one clean stem pass, feature-space views
                return devries_views(bank.stem(ims[0], "base"))
            return [bank.stem(im, "base") for im in ims]
        if tav:                                  # transform-aware views: image aug -> region mixing
            ims = [v.to(DEVICE, non_blocking=True) for v in batch[:-2]]
            prms = [q.to(DEVICE, non_blocking=True).float() for q in batch[-2:]]
            out, tav_targets[:] = [], []
            for k, im in enumerate(ims):
                v, wg = mix_with_weights(bank, im, a.mix_alpha, V3["grid"])
                out.append(v)
                if k < 2:
                    tav_targets.append((prms[k], wg))
            return out
        if eas:                                  # enhancement views -> region mixing -> suppression -> crop
            ims = [v.to(DEVICE, non_blocking=True) for v in batch]
            vs = [spatial_mix_views(bank, im, 1, a.mix_alpha, V3["grid"])[0] for im in ims]
            if a.supp_beta > 0:
                vs[0], vs[1] = agreement_suppress(vs[0], vs[1], a.supp_beta, a.supp_window)
            g = [feature_rrc(v, V3["crop"], out_size=fsize) for v in vs[:2]]
            return g + [feature_rrc(v, V3["local_crop"], out_size=fsize // 2) for v in vs[2:]]
        if cmv:                                  # each view: own image aug, encoded by a DIFFERENT member
            ims = [v.to(DEVICE, non_blocking=True) for v in batch]
            B, K = ims[0].shape[0], len(bank.names)
            a_ = torch.randint(0, K, (B,), device=DEVICE)
            idx = [a_, (a_ + torch.randint(1, K, (B,), device=DEVICE)) % K]     # two distinct members
            idx += [torch.randint(0, K, (B,), device=DEVICE) for _ in ims[2:]]  # DINO local crops
            return [bank.member_view(im, i) for im, i in zip(ims, idx)]
        if v5:                                   # each view: own image aug + own random branch subset
            ims = [v.to(DEVICE, non_blocking=True) for v in batch]
            return [bank.fused(im, drop=a.branch_drop) for im in ims]
        if v4:
            ims = [v.to(DEVICE, non_blocking=True) for v in batch]
            return [anchored_mix_view(bank, im, a.beta_max, V3["grid"], a.bank_p, a.mix_alpha) for im in ims]
        if v3:                                   # region-level mixing + per-sample feature RRC
            if hybrid:
                ims = [v.to(DEVICE, non_blocking=True) for v in batch]
                vs = [spatial_mix_views(bank, im, 1, a.mix_alpha, V3["grid"])[0] for im in ims]
            else:                                # one encoder pass, n independent mixtures
                vs = spatial_mix_views(bank, batch.to(DEVICE, non_blocking=True),
                                       6 if a.method == "dino" else 2, a.mix_alpha, V3["grid"])
            g = [feature_rrc(v, V3["crop"], out_size=fsize) for v in vs[:2]]
            return g + [feature_rrc(v, V3["local_crop"], out_size=fsize // 2) for v in vs[2:]]
        if hybrid:                               # safe image aug -> one feature view each
            ims = [v.to(DEVICE, non_blocking=True) for v in batch]
            return [bank.views(im, 1, a.mix_alpha or None, a.channel_drop)[0] for im in ims]
        x = batch.to(DEVICE, non_blocking=True)  # pure feature-space views
        n = 6 if a.method == "dino" else 2
        vs = bank.views(x, n, a.mix_alpha or None, a.channel_drop)
        if a.method == "dino":
            vs = [feature_crop(v, C.FEAT_GLOBAL_CROP, fsize) for v in vs[:2]] + \
                 [feature_crop(v, C.FEAT_LOCAL_CROP, fsize // 2) for v in vs[2:]]
        return vs

    log, step = [], 0
    for ep in range(a.epochs):
        model.train(); bank is not None and bank.train()
        t0, tot, aux_tot = time.time(), 0.0, {}
        for batch, _ in loader:
            lr = C.SSL_LR * (step / warm if step < warm else
                             0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, max_steps - warm))))
            for g in opt.param_groups:
                g["lr"] = lr
            views = make_views(batch)
            captured.clear()
            if cacl_lv:
                loss, alog = cacl_loss(model, views[0], views[1], views[2], cparts, step, max_steps, AMP)
                for k, v in alog.items():
                    aux_tot[k] = aux_tot.get(k, 0.0) + v
                views = views[0]
            elif fa == "fa-mochi" and a.method == "simclr":
                loss = mochi_ntxent(model.z(views[0]), model.z(views[1]))
            else:
                loss = model.loss(views, step, max_steps, ep)
            if tav and parts:
                la, alog = aux_loss(model.aux, captured, tav_targets, parts)
                loss = loss + a.aux_w * la
                for k, v in alog.items():
                    aux_tot[k] = aux_tot.get(k, 0.0) + v
            opt.zero_grad(set_to_none=True)
            loss.backward()
            model.after_backward(ep)
            opt.step()
            tot += loss.item(); step += 1
            if a.max_steps and step >= a.max_steps:
                print(f"smoke ok: {step} steps, loss {loss.item():.4f}, views {[tuple(v.shape) for v in views]}")
                return
        log.append({"epoch": ep + 1, "loss": tot / steps_per_epoch})
        aux_s = " ".join(f"{k}={v/steps_per_epoch:.3f}" for k, v in sorted(aux_tot.items()))
        print(f"[{run}] ep {ep+1:03d}/{a.epochs} loss={tot/steps_per_epoch:.4f} {aux_s} ({time.time()-t0:.0f}s)")
        torch.save({"backbone": model.backbone.state_dict(), "method": a.method,
                    "condition": cond, "bank": bank_tag, "level": a.level, "stem": a.stem,
                    "fused": bool(v5), "cmv": bool(cmv),
                    "epoch": ep + 1, "args": vars(a),
                    "feat_mean": None if bank is None else bank.mean.cpu(),
                    "feat_std": None if bank is None else bank.std.cpu()},
                   C.SSL_DIR / f"{run}.pt")

    with open(C.SSL_DIR / f"{run}_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=log[0]); w.writeheader(); w.writerows(log)


if __name__ == "__main__":
    main()
