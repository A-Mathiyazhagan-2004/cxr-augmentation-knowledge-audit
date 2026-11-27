"""Cross-member views (CMV): each view = features of ONE specialised bank member, members differ between views."""
import shutil

# ---------------------------------------------------------------- common.py
p = "common.py"
shutil.copy(p, p + ".bak_v6pre")
s = open(p).read()
old = '''    def stem(self, x, mode="fused"):
        return self.fused(x)
'''
new = '''    @torch.no_grad()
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
'''
assert s.count(old) == 1
s = s.replace(old, new)
open(p, "w").write(s)

# ---------------------------------------------------------------- pretrain_ssl.py
p = "pretrain_ssl.py"
shutil.copy(p, p + ".bak_v6pre")
s = open(p).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


rep('''    v5 = cond.split("+")[0].startswith("v5")      # v5 = safe image aug + fused multi-branch features
    if v4 or v5:''', '''    v5 = cond.split("+")[0].startswith("v5")      # v5 = safe image aug + fused multi-branch features
    cmv = cond.startswith("cmv")                  # cross-member views: cmv-<bank>, e.g. cmv-v5
    if cmv:
        v5 = False
    if v4 or v5 or cmv:''')
rep('''    if v5:
        bank_tag = cond.split("+")[0]''', '''    if v5:
        bank_tag = cond.split("+")[0]
    if cmv:
        bank_tag = cond.split("-", 1)[1]''')
rep('''        bank = FusedBank(bank_tag, level=a.level) if v5 else \\''',
    '''        bank = FusedBank(bank_tag, level=a.level) if (v5 or cmv) else \\''')
rep('''        if v5:                                   # each view: own image aug + own random branch subset''',
    '''        if cmv:                                  # each view: own image aug, encoded by a DIFFERENT member
            ims = [v.to(DEVICE, non_blocking=True) for v in batch]
            B, K = ims[0].shape[0], len(bank.names)
            a_ = torch.randint(0, K, (B,), device=DEVICE)
            idx = [a_, (a_ + torch.randint(1, K, (B,), device=DEVICE)) % K]     # two distinct members
            idx += [torch.randint(0, K, (B,), device=DEVICE) for _ in ims[2:]]  # DINO local crops
            return [bank.member_view(im, i) for im, i in zip(ims, idx)]
        if v5:                                   # each view: own image aug + own random branch subset''')
rep('''                    "fused": bool(v5),''', '''                    "fused": bool(v5), "cmv": bool(cmv),''')
open(p, "w").write(s)

# ---------------------------------------------------------------- evaluate.py
p = "evaluate.py"
shutil.copy(p, p + ".bak_v6pre")
s = open(p).read()
rep('''    if ck.get("fused"):''', '''    if ck.get("cmv"):                         # cross-member views: single-member 128-ch input
        bank = FusedBank(ck["bank"], level=level)
        bank.mean.copy_(ck["feat_mean"].to(DEVICE)); bank.std.copy_(ck["feat_std"].to(DEVICE))
        bb = FeatureResNet(LEVEL_SHAPE[level][0])
        bb.load_state_dict(ck["backbone"]); bb.to(DEVICE).eval()
        bank.eval(); bank.cmv = True
        return ck, bb, bank
    if ck.get("fused"):''')
rep('''        x = x.to(DEVICE)
        out.append(bb(bank.stem(x, mode) if bank is not None else x).cpu())''',
    '''        x = x.to(DEVICE)
        if getattr(bank, "cmv", False) and mode == "mean":   # average embedding over all members
            out.append(torch.stack([bb(f) for f in bank.all_members(x)]).mean(0).cpu())
        elif getattr(bank, "cmv", False):
            out.append(bb(bank.stem(x, "base")).cpu())
        else:
            out.append(bb(bank.stem(x, mode) if bank is not None else x).cpu())''')
open(p, "w").write(s)
print("patched v6")
