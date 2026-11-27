"""Feature-space augmentation comparators for the L0 level (no image augmentation).

fa-devries  DeVries & Taylor (2017): extrapolation away from the nearest neighbour in feature space,
            c' = c + lam (c - c_nn). Applied to the normalised base-stem feature map; the neighbour is the most
            similar other radiograph in the batch (cosine of pooled features). lam ~ U(0, LAM_MAX) per view
            (DeVries use a fixed 0.5; sampling makes the two views differ) plus Gaussian noise of std SIGMA.
fa-mochi    the same views + MoCHi hard-negative mixing (Kalantidis et al., 2020) inside the SimCLR NT-Xent loss:
            for every anchor, S synthetic negatives mix two of its N hardest negatives and S2 mix the anchor with
            one of them (beta < 0.5). Synthetic negatives carry no gradient.
"""
import torch
import torch.nn.functional as F

LAM_MAX, SIGMA = 0.5, 0.1
N_HARD, S_MIX, S_SELF = 64, 64, 32


@torch.no_grad()
def devries_views(f, n=2, lam_max=LAM_MAX, sigma=SIGMA):
    B = f.shape[0]
    g = F.normalize(f.float().mean((2, 3)), dim=1)
    s = g @ g.t()
    s.fill_diagonal_(-2.0)
    d = f - f[s.argmax(1)]
    return [f + torch.rand(B, 1, 1, 1, device=f.device) * lam_max * d + sigma * torch.randn_like(f)
            for _ in range(n)]


def mochi_ntxent(z0, z1, tau=0.2, n_hard=N_HARD, s_mix=S_MIX, s_self=S_SELF):
    z = F.normalize(torch.cat([z0, z1]).float(), dim=1)
    B2, dev = z.shape[0], z.device
    B = B2 // 2
    rows = torch.arange(B2, device=dev)
    pos_idx = torch.cat([torch.arange(B, B2), torch.arange(0, B)]).to(dev)
    sim = z @ z.t()
    pos = sim[rows, pos_idx]
    valid = torch.ones(B2, B2, dtype=torch.bool, device=dev)
    valid[rows, rows] = False
    valid[rows, pos_idx] = False
    neg = sim.masked_fill(~valid, float("-inf"))
    with torch.no_grad():
        zd = z.detach()
        top = neg.topk(min(n_hard, B2 - 2), dim=1).indices                     # [B2, N]
        hard = zd[top]                                                           # [B2, N, d]
        N = hard.shape[1]
        r = rows[:, None]
        i = torch.randint(0, N, (B2, s_mix), device=dev); j = torch.randint(0, N, (B2, s_mix), device=dev)
        a = torch.rand(B2, s_mix, 1, device=dev)
        h = F.normalize(a * hard[r, i] + (1 - a) * hard[r, j], dim=-1)
        k = torch.randint(0, N, (B2, s_self), device=dev)
        b = torch.rand(B2, s_self, 1, device=dev) * 0.5
        h2 = F.normalize(b * zd[:, None] + (1 - b) * hard[r, k], dim=-1)
        syn = torch.cat([h, h2], 1)
    syn_sim = torch.einsum("bd,bkd->bk", z, syn)
    logits = torch.cat([pos[:, None], neg, syn_sim], 1) / tau
    return F.cross_entropy(logits, torch.zeros(B2, dtype=torch.long, device=dev))
