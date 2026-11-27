"""Collect every study result into printed tables + CSVs in outputs/results/summary/."""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, ".")
import config as C
from stats import delong_test

R = C.RESULTS_DIR
OUT = R / "summary"; OUT.mkdir(exist_ok=True)
TASKS = ["iu_cardiomegaly", "iu_opacity", "iu_atelectasis", "sz_tb", "mg_tb", "js_nodule"]
pd.set_option("display.width", 250)

d = pd.read_csv(R / "auroc.csv").drop_duplicates(["run", "task"], keep="last")
d = d[d.run.str.contains("_e100_s")]
d["cond"] = d.run.str.extract(r"^[a-z]+_(.+)_L3_sae_e100_s\d$")[0]
d["seed"] = d.run.str.extract(r"_s(\d)$")[0].astype(int)


def table(sub, index):
    p = sub.pivot_table(index=index, columns="task", values="auroc")[TASKS]
    p["mean"] = p.mean(1)
    return p


s0 = d[d.seed == 0]
t1 = table(s0, ["method", "cond"]); t1.round(3).to_csv(OUT / "t1_seed0_all.csv")
print("=== T1 seed 0, all runs\n", t1.round(3).to_string())

lv = s0[s0.cond.isin(["none", "v3", "safe", "moderate", "standard"])]
t1b = table(lv, "cond"); t1b.round(3).to_csv(OUT / "t1b_levels_mean3fw.csv")
print("=== T1b level means over 3 frameworks\n", t1b.round(3).to_string())

# SimCLR 3 seeds
sim = d[(d.method == "simclr") & d.cond.isin(["none", "safe", "moderate", "standard", "cacl-L2-noknow", "cacl-L3-noknow"])]
g = sim.pivot_table(index=["cond", "seed"], columns="task", values="auroc")[TASKS]
g["mean"] = g.mean(1)
m, sd = g.groupby(level=0).mean(), g.groupby(level=0).std()
n = g.groupby(level=0).size()
fmt = m.round(3).astype(str) + " ± " + sd.round(3).astype(str)
fmt["n_seeds"] = n
fmt.to_csv(OUT / "t2_simclr_3seeds.csv")
print("=== T2 SimCLR mean ± sd over seeds\n", fmt.to_string())

# paired DeLong per seed: CA-CL vs plain at same level, and L2 vs L3 etc.
rows = []
pairs = [("cacl-L3-noknow", "standard"), ("cacl-L2-noknow", "moderate"), ("moderate", "standard"),
         ("safe", "none"), ("moderate", "none")]
for a, b in pairs:
    for s in (0, 1, 2):
        for t in TASKS:
            fa = R / f"pred_simclr_{a}_L3_sae_e100_s{s}_{t}_bNone.npz"
            fb = R / f"pred_simclr_{b}_L3_sae_e100_s{s}_{t}_bNone.npz"
            if not (fa.exists() and fb.exists()):
                continue
            A, B = np.load(fa), np.load(fb)
            assert (A["y"] == B["y"]).all()
            res = delong_test(A["y"], A["p"], B["p"])
            pval = res[-1] if isinstance(res, (tuple, list)) else res
            rows.append({"a": a, "b": b, "seed": s, "task": t, "p": float(pval)})
dl = pd.DataFrame(rows)
dl.to_csv(OUT / "t2b_delong.csv", index=False)
print("=== T2b DeLong p<0.05 count per comparison (of seeds x tasks)")
print(dl.assign(sig=dl.p < 0.05).groupby(["a", "b"]).agg(n=("p", "size"), sig=("sig", "sum")).to_string())
# which significant, with direction
sgn = []
for r in dl[dl.p < 0.05].itertuples():
    ra = d[(d.run == f"simclr_{r.a}_L3_sae_e100_s{r.seed}") & (d.task == r.task)].auroc.iloc[0]
    rb = d[(d.run == f"simclr_{r.b}_L3_sae_e100_s{r.seed}") & (d.task == r.task)].auroc.iloc[0]
    sgn.append(f"{r.a} vs {r.b} s{r.seed} {r.task}: {ra:.3f} vs {rb:.3f} p={r.p:.3g}")
print("\n".join(sgn))

# ablations seed 0
ab = s0[(s0.method == "simclr") & s0.cond.str.startswith("cacl")]
t3 = table(ab, "cond"); t3.round(3).to_csv(OUT / "t3_ablation.csv")
print("=== T3 CA-CL ablations (SimCLR s0)\n", t3.round(3).to_string())

# frameworks seed 0
fw = s0[s0.cond.isin(["moderate", "standard", "cacl-L2-noknow", "cacl-L3-noknow"])]
t4 = table(fw, ["method", "cond"]); t4.round(3).to_csv(OUT / "t4_frameworks.csv")
print("=== T4 CA-CL vs plain, 3 frameworks s0\n", t4.round(3).to_string())

fa = s0[(s0.method == "simclr") & s0.cond.isin(["none", "v3", "fa-devries", "fa-mochi"])]
t5 = table(fa, "cond"); t5.round(3).to_csv(OUT / "t5_feature_aug.csv")
print("=== T5 L0 feature augmentation (SimCLR s0)\n", t5.round(3).to_string())

# acquisition
a = pd.read_csv(R / "acquisition.csv").drop_duplicates(["run", "task", "subset"], keep="last")
a["cond"] = a.run.str.extract(r"^[a-z]+_(.+)_L3_sae_e100_s\d$")[0]
a["method"] = a.run.str.split("_").str[0]
keep = ["none", "v3", "fa-devries", "fa-mochi", "safe", "moderate", "standard", "cacl-L2-noknow", "cacl-L3-noknow",
        "cacl-L3-full", "cacl-L2-full"]
a = a[a.cond.isin(keep)]
piv = a.pivot_table(index=["method", "cond"], columns=["task", "subset"], values="auroc")
exc = a[a.subset == "all"].pivot_table(index=["method", "cond"], columns="task", values="ap_normal_excess")
t6 = piv.round(3)
t6[("excess", "effusion")] = exc["effusion"].round(3); t6[("excess", "cardiomegaly")] = exc["cardiomegaly"].round(3)
t6.to_csv(OUT / "t6_acquisition.csv")
print("=== T6 NIH acquisition\n", t6.to_string())
print("=== T6b means over frameworks by condition\n",
      t6.groupby(level=1).mean().round(3).loc[[k for k in keep if k in t6.index.get_level_values(1)]].to_string())

for tag in ("", "_L1"):
    c = pd.read_csv(R / f"clinical_confidence{tag}.csv")
    t7 = c.pivot_table(index="level", columns="task", values="auroc_aug").round(3)
    t7["conf_drop"] = c.groupby("level").true_conf_drop.mean().round(3)
    t7["flip"] = c.groupby("level").decision_flip.mean().round(3)
    t7["ece"] = c.groupby("level").ece_aug.mean().round(3)
    t7.to_csv(OUT / f"t7_confidence{tag or '_clean'}.csv")
    print(f"=== T7 confidence {tag or 'clean-ref'}\n", t7.to_string())
    cl = R / f"clinical_conf_vs_lesion{tag}.csv"
    if cl.exists():
        print(pd.read_csv(cl).round(3).to_string())
