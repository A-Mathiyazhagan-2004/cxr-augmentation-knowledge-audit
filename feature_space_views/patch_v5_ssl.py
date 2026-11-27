import shutil
# ---------------------------------------------------------------- pretrain_ssl.py
p = "pretrain_ssl.py"
shutil.copy(p, p + ".bak_v5pre")
s = open(p).read()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old, s.count(old))
    s = s.replace(old, new)


rep("from common import (DEVICE, LEVEL_SHAPE, ArrayDataset, FeatureBank, cached_images,",
    "from common import (DEVICE, LEVEL_SHAPE, ArrayDataset, FeatureBank, FusedBank, cached_images,")
rep('''    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: stop after N steps")''',
    '''    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: stop after N steps")
    ap.add_argument("--branch-drop", type=float, default=0.5,
                    help="v5: per-sample probability of hiding each non-base branch in a view")''')
rep('''    if v4:
        hybrid = True ''', '''    v5 = cond.split("+")[0].startswith("v5")      # v5 = safe image aug + fused multi-branch features
    if v4 or v5:
        hybrid = True ''')
rep('''    bank_tag = ("v2" if (v3 or v4) else cond.replace("+safe", "")) if not image_cond else "v2"''',
    '''    bank_tag = ("v2" if (v3 or v4) else cond.replace("+safe", "")) if not image_cond else "v2"
    if v5:
        bank_tag = cond.split("+")[0]''')
rep('''        (f"_ex-{a.exclude}" if a.exclude else "") + f"_s{a.seed}"''',
    '''        (f"_ex-{a.exclude}" if a.exclude else "") + \\
        (f"_bd{a.branch_drop}" if v5 and a.branch_drop != 0.5 else "") + f"_s{a.seed}"''')
rep('''    if a.stem == "sae":
        bank = FeatureBank(bank_tag, level=a.level, exclude=exclude)''',
    '''    if a.stem == "sae":
        bank = FusedBank(bank_tag, level=a.level) if v5 else \\
            FeatureBank(bank_tag, level=a.level, exclude=exclude)''')
rep('''    in_ch = LEVEL_SHAPE[a.level][0]
    fsize''', '''    in_ch = bank.out_channels if v5 else LEVEL_SHAPE[a.level][0]
    fsize''')
rep('''        if v4:
            ims = [v.to(DEVICE, non_blocking=True) for v in batch]''',
    '''        if v5:                                   # each view: own image aug + own random branch subset
            ims = [v.to(DEVICE, non_blocking=True) for v in batch]
            return [bank.fused(im, drop=a.branch_drop) for im in ims]
        if v4:
            ims = [v.to(DEVICE, non_blocking=True) for v in batch]''')
rep('''                    "condition": cond, "bank": bank_tag, "level": a.level, "stem": a.stem,''',
    '''                    "condition": cond, "bank": bank_tag, "level": a.level, "stem": a.stem,
                    "fused": bool(v5),''')
open(p, "w").write(s)

# ---------------------------------------------------------------- evaluate.py
p = "evaluate.py"
shutil.copy(p, p + ".bak_v5pre")
s = open(p).read()
rep("from common import DEVICE, LEVEL_SHAPE, ArrayDataset, FeatureBank, cached_images, get_splits, task_split",
    "from common import DEVICE, LEVEL_SHAPE, ArrayDataset, FeatureBank, FusedBank, cached_images, get_splits, task_split")
rep('''    level, stem = ck["level"], ck["stem"]
    bb = pixel_resnet18()''', '''    level, stem = ck["level"], ck["stem"]
    if ck.get("fused"):                       # v5: test input = all branch features, no dropout
        bank = FusedBank(ck["bank"], level=level)
        bank.mean.copy_(ck["feat_mean"].to(DEVICE)); bank.std.copy_(ck["feat_std"].to(DEVICE))
        bb = FeatureResNet(bank.out_channels)
        bb.load_state_dict(ck["backbone"]); bb.to(DEVICE).eval()
        return ck, bb, bank.eval()
    bb = pixel_resnet18()''')
open(p, "w").write(s)
print("patched")
