"""Clinically-aware contrastive learning (CA-CL): Know -> Correct -> Discount.

Views are made on the CPU with recorded parameters and an exact pixel-identity map (every original pixel has a unique
id; geometry is applied to the id map with nearest interpolation and the same parameters as the image).

KNOW      a validity head predicts four rule-based clinical-validity targets per view (free: we generated the view):
          laterality_ok (no mirror), field_ok (>= FIELD_TAU of each image half kept: both lung fields present),
          exposure_ok (brightness and contrast factors inside EXPOSURE_RANGE), sharpness_ok (blur sigma <= SHARP_MAX).
CORRECT   each view's final feature map (8x8) is mapped back to ORIGINAL-image cells using the id map (undoes
          flip, rotation and crop). (a) the framework loss uses features pooled over the cells BOTH views contain;
          (b) a dense term makes the two views agree cell-by-cell at the same anatomical location.
DISCOUNT  positive pairs are weighted by what cannot be undone: sqrt(shared-cell IoU) x soft exposure x soft
          sharpness, normalised to mean 1 in the batch.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode
from torchvision.transforms import RandomResizedCrop as RRC

S = 128                    # image size
G = 8                      # final feature-map grid (backbone output 8x8)
CELL = S // G
FIELD_TAU = 0.6
EXPOSURE_RANGE = (0.8, 1.25)
SHARP_MAX = 1.0

RECIPES = {   # identical to levels.py / pretrain_ssl.image_transform
    "L2": dict(rot=20.0, scale=(0.4, 1.0), ratio=(3 / 4, 4 / 3), pflip=0.5, jit=0.4, pjit=0.8, blur=(0.1, 1.0), pblur=0.3),
    "L3": dict(rot=0.0, scale=(0.2, 1.0), ratio=(3 / 4, 4 / 3), pflip=0.5, jit=0.8, pjit=0.8, blur=(0.1, 2.0), pblur=0.5),
}
IDS = torch.arange(1, S * S + 1, dtype=torch.float32).view(1, S, S)
COL = (torch.arange(S * S) % S)                     # original column of id-1


def _u(lo, hi):
    return float(torch.empty(1).uniform_(lo, hi))


class CACLViews:
    """x [1,S,S] -> [v1, v2, id1, id2, t1, t2]; t = [lat_ok, field_ok, exp_ok, sharp_ok, exp_soft, sharp_soft]."""
    def __init__(self, level):
        self.r = RECIPES[level]

    def one(self, x):
        r = self.r
        idm = IDS.clone()
        if r["rot"] > 0:
            th = _u(-r["rot"], r["rot"])
            x = TF.rotate(x, th, interpolation=InterpolationMode.BILINEAR)
            idm = TF.rotate(idm, th, interpolation=InterpolationMode.NEAREST)
        i, j, h, w = RRC.get_params(x, r["scale"], r["ratio"])
        x = TF.resized_crop(x, i, j, h, w, [S, S], antialias=True)
        idm = TF.resized_crop(idm, i, j, h, w, [S, S], interpolation=InterpolationMode.NEAREST)
        flip = float(torch.rand(1) < r["pflip"])
        if flip:
            x, idm = TF.hflip(x), TF.hflip(idm)
        b = c = 1.0
        if float(torch.rand(1)) < r["pjit"]:
            b = _u(max(0.0, 1 - r["jit"]), 1 + r["jit"]); c = _u(max(0.0, 1 - r["jit"]), 1 + r["jit"])
            x = TF.adjust_contrast(TF.adjust_brightness(x, b), c)
        sig = 0.0
        if float(torch.rand(1)) < r["pblur"]:
            sig = _u(*r["blur"])
            x = TF.gaussian_blur(x, [9, 9], [sig, sig])
        idm = idm.round().long()
        present = torch.zeros(S * S + 1, dtype=torch.bool)
        present[idm.reshape(-1)] = True
        present = present[1:]
        left = present[COL < S // 2].float().mean().item()
        right = present[COL >= S // 2].float().mean().item()
        lo, hi = EXPOSURE_RANGE
        exp_ok = float(lo <= b <= hi and lo <= c <= hi)
        excess = max(0.0, abs(math.log(max(b, 1e-3))) - math.log(hi)) + max(0.0, abs(math.log(max(c, 1e-3))) - math.log(hi))
        t = torch.tensor([1 - flip, float(min(left, right) >= FIELD_TAU), exp_ok, float(sig <= SHARP_MAX),
                          math.exp(-excess), math.exp(-max(0.0, sig - SHARP_MAX))])
        return x.clamp(0, 1), idm.to(torch.int32), t

    def __call__(self, x):
        a, b = self.one(x), self.one(x)
        return [a[0], b[0], a[1], b[1], a[2], b[2]]


def cell_index(idm):
    """idm [B,1,S,S] int -> original cell (0..G*G-1) of each view cell, -1 where the view shows padding."""
    c = idm[:, 0, CELL // 2::CELL, CELL // 2::CELL].reshape(idm.shape[0], -1).long()   # centre pixel of each cell
    pix = c - 1
    oc = (pix // S) // CELL * G + (pix % S) // CELL
    return torch.where(c > 0, oc, torch.full_like(oc, -1))


def to_canonical(fm, idx):
    """fm [B,D,G,G] view-space map -> [B,D,G*G] map on ORIGINAL cells (mean of view cells landing there), occupancy."""
    B, D = fm.shape[:2]
    A = (idx.unsqueeze(-1) == torch.arange(G * G, device=fm.device)).float()          # [B,view,orig]
    cnt = A.sum(1)                                                                       # [B,orig]
    Fc = torch.einsum("bdv,bvo->bdo", fm.float().reshape(B, D, -1), A) / cnt.clamp_min(1).unsqueeze(1)
    return Fc, cnt > 0


def shared_pool(Fc, occ_self, shared):
    """Mean over shared original cells; falls back to the view's own cells when nothing is shared."""
    m = torch.where(shared.any(1, keepdim=True), shared, occ_self).float()
    return (Fc * m.unsqueeze(1)).sum(-1) / m.sum(-1, keepdim=True).clamp_min(1)


def weighted_ntxent(z0, z1, w, tau=0.2):
    z = F.normalize(torch.cat([z0, z1]), dim=1)
    B = z0.shape[0]
    sim = z @ z.t() / tau
    sim.fill_diagonal_(float("-inf"))
    tgt = torch.cat([torch.arange(B, 2 * B), torch.arange(0, B)]).to(z.device)
    l = F.cross_entropy(sim, tgt, reduction="none")
    ww = torch.cat([w, w])
    return (ww * l).sum() / ww.sum()


class KnowHead(nn.Module):
    def __init__(self, D):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(D, 256), nn.ReLU(inplace=True), nn.Linear(256, 4))

    def forward(self, fm):
        return self.mlp(fm.float().mean((2, 3)))


class DenseHead(nn.Module):
    """1x1 projector + predictor for the cell-wise consistency term (SimSiam-style, stop-gradient)."""
    def __init__(self, D, d=128):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(D, 256), nn.ReLU(inplace=True), nn.Linear(256, d))
        self.pred = nn.Sequential(nn.Linear(d, 256), nn.ReLU(inplace=True), nn.Linear(256, d))

    def forward(self, Fc):                       # Fc [B,D,N] -> P, Q [B,N,d]
        P = self.proj(Fc.transpose(1, 2))
        return P, self.pred(P)


def feature_map(bb, x, amp=True):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        return bb.net[:-2](x)


def cacl_loss(model, stems, ids, tg, parts, step, max_steps, amp=True, w_know=0.5, w_dense=0.5):
    """model: pretrain_ssl.SSL (+ .know, .dense); stems: 2 stem feature maps; ids: 2 id maps; tg: 2 target tensors."""
    from lightly.models.utils import update_momentum
    from lightly.utils.scheduler import cosine_schedule
    m, logs = model.method, {}
    if m in ("moco", "byol"):
        mom = cosine_schedule(step, max_steps, 0.996, 1.0)
        update_momentum(model.backbone, model.bb_m, mom); update_momentum(model.head, model.head_m, mom)
    fms = [feature_map(model.backbone, s, amp) for s in stems]
    idx = [cell_index(i) for i in ids]
    can = [to_canonical(f, i) for f, i in zip(fms, idx)]
    occ0, occ1 = can[0][1], can[1][1]
    shared = occ0 & occ1
    correct = "correct" in parts
    if correct:
        pooled = [shared_pool(can[0][0], occ0, shared), shared_pool(can[1][0], occ1, shared)]
    else:
        pooled = [f.float().mean((2, 3)) for f in fms]
    B = fms[0].shape[0]
    if "discount" in parts:
        iou = shared.sum(1).float() / (occ0 | occ1).sum(1).float().clamp_min(1)
        w = iou.sqrt() * tg[0][:, 4] * tg[0][:, 5] * tg[1][:, 4] * tg[1][:, 5]
        w = (w / w.mean().clamp_min(1e-6)).detach()
        logs["w_min"] = w.min().item()
    else:
        w = torch.ones(B, device=fms[0].device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        z = [model.head(p) for p in pooled]
    z = [q.float() for q in z]
    if m == "simclr":
        loss = weighted_ntxent(z[0], z[1], w)
    elif m == "byol":
        with torch.no_grad():
            fmm = [feature_map(model.bb_m, s, amp) for s in stems]
            canm = [to_canonical(f, i) for f, i in zip(fmm, idx)]
            pm = [shared_pool(canm[0][0], occ0, shared), shared_pool(canm[1][0], occ1, shared)] if correct \
                else [f.float().mean((2, 3)) for f in fmm]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                t = [model.head_m(p).float() for p in pm]
        p = [model.pred(q) for q in z]
        nc = lambda a, b: -(F.normalize(a, dim=1) * F.normalize(b, dim=1)).sum(1)
        loss = (w * 0.5 * (nc(p[0], t[1]) + nc(p[1], t[0]))).sum() / w.sum()
    elif m == "moco":                            # memory-bank InfoNCE (lightly); pair weights not applied
        with torch.no_grad():
            fk = feature_map(model.bb_m, stems[1], amp)
            ck = to_canonical(fk, idx[1])
            pk = shared_pool(ck[0], occ1, shared) if correct else fk.float().mean((2, 3))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                k = model.head_m(pk).float()
        loss = model.crit(z[0], k)
    else:
        raise ValueError(f"cacl not implemented for {m}")
    logs["ssl"] = loss.item()
    if correct and hasattr(model, "dense"):
        P0, Q0 = model.dense(can[0][0]); P1, Q1 = model.dense(can[1][0])
        cs = lambda a, b: (F.normalize(a, dim=-1) * F.normalize(b.detach(), dim=-1)).sum(-1)    # [B,N]
        dl = 1 - 0.5 * (cs(Q0, P1) + cs(Q1, P0))
        sh = shared.float()
        ld = (dl * sh).sum() / sh.sum().clamp_min(1)
        loss = loss + w_dense * ld; logs["dense"] = ld.item()
    if "know" in parts and hasattr(model, "know"):
        lk = sum(F.binary_cross_entropy_with_logits(model.know(f), t[:, :4]) for f, t in zip(fms, tg)) / 2
        loss = loss + w_know * lk; logs["know"] = lk.item()
    logs["shared"] = shared.float().mean().item()
    return loss, logs
