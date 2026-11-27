"""Final summary tables (with uncertainty) for the knowledge audit, LOO, consequences and expert checks."""
import os
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

os.chdir(__import__("pathlib").Path(__file__).resolve().parents[1] / "outputs" / "results")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
OUT = "summary"
os.makedirs(OUT, exist_ok=True)


def wilson(p, n, z=1.96):
    p = np.asarray(p, float); den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return c - h, c + h


def msd(x):
    x = np.asarray(x, float)
    return f"{x.mean():.3f} ± {x.std(ddof=1):.3f}" if len(x) > 1 else f"{x.mean():.3f}"


# ---- 1. LOO causal table (SimCLR, SAE stem): K1 typicality AUROC + downstream AUROC
k = pd.concat([pd.read_csv(f) for f in ("knowledge_ssl.csv", "knowledge_ssl_loo.csv", "knowledge_ssl_loo2.csv") if os.path.exists(f)]).drop_duplicates("model")
k["cond"] = k.model.str.extract(r"^simclr_(.+)_L3_sae")[0]
k["seed"] = k.model.str.extract(r"_s(\d)$")[0]
au = pd.read_csv("auroc.csv")
au = au[(au.method == "simclr") & (au.stem == "sae") & au.budget.isna() & (au.task != "nih")]
au_run = au.groupby("run").auroc.mean()
rows = []
for c in ["none", "standard", "standard-noflip", "standard-nojit", "standard-nocrop", "standard-noblur"]:
    d = k[k.cond == c]
    r = {"condition": c, "n_seeds": len(d)}
    for col in ["K1_typ_flip", "K1_typ_exposure", "K1_typ_crop", "K1_typ_blur", "K1_typ_plausible", "K2_probe_flip"]:
        r[col] = msd(d[col])
    r["mean_task_auroc"] = msd([au_run.get(m, np.nan) for m in d.model])
    rows.append(r)
loo = pd.DataFrame(rows)
print("== LOO\n", loo.to_string()); loo.to_csv(f"{OUT}/final_loo.csv", index=False)

# ---- 2. Typicality by level, across SSL methods (seed 0 SAE + extra seeds for SimCLR)
k2 = pd.read_csv("knowledge_ssl.csv")
k2 = k2[k2.model.str.contains("_sae_")]
k2["method"] = k2.model.str.split("_").str[0]; k2["cond"] = k2.model.str.extract(r"^\w+?_(.+)_L3_sae")[0]
lvl = k2.groupby("cond")[["K1_typ_flip", "K1_typ_exposure", "K1_typ_crop", "K1_typ_plausible"]].agg(["mean", "std"]).round(3)
print("== K1 by condition (3 SSL methods)\n", lvl)
lvl.to_csv(f"{OUT}/final_k1_by_condition.csv")

# ---- 3. Supervised dose-response: K9 abstain AUROC / degraded-confident by level
s = pd.read_csv("knowledge_consequences_sup.csv")
s["level"] = s.model.map(lambda m: "L1" if m.endswith("_L1") else "L2" if m.endswith("_L2") else
                          "L3" if m.endswith("_L3") else "L0")
s["lvl"] = s.level.str[1].astype(int)
print("== sup K9\n", s[["model", "task", "auroc_clean", "K9_abstain_auroc", "K9_degraded_confident",
                         "S2_extra_FP_per1000", "S3_collimated_miss_per1000"]].round(3).to_string())
rho, p = spearmanr(s.lvl, s.K9_abstain_auroc)
print(f"Spearman level vs abstain AUROC (sup, n={len(s)}): rho={rho:.3f} p={p:.4f}")
gs = pd.read_csv("knowledge_grounding_sup.csv")
print("== sup grounding\n", gs.round(3).to_string())

# ---- 4. SSL consequences aggregated by condition (seed-0 SAE, 3 methods)
c = pd.read_csv("knowledge_consequences_ssl.csv")
c = c[c.model.str.contains("_sae_") & ~c.model.str.contains("standard-no")]
c["cond"] = c.model.str.extract(r"^\w+?_(.+)_L3_sae")[0]
agg = c.groupby("cond").agg(S2_extra_FP=("S2_extra_FP_per1000", "mean"), K9_abstain=("K9_abstain_auroc", "mean"),
                           K9_deg_conf=("K9_degraded_confident", "mean"), K9_clean_conf=("K9_clean_confident", "mean"),
                           S1_flip_acc=("S1_flip_accepted_per1000", "mean"),
                           S2_acc=("S2_underexp_accepted_per1000", "mean")).round(3)
cm = c[c.task == "iu_cardiomegaly"].groupby("cond")[["S3_clean_miss_per1000", "S3_collimated_miss_per1000"]].mean().round(1)
agg = agg.join(cm)
print("== SSL consequences by condition\n", agg.to_string()); agg.to_csv(f"{OUT}/final_ssl_consequences.csv")
print("K9 abstain AUROC < 0.5 in", int((c.K9_abstain_auroc < 0.5).sum()), "of", len(c), "SSL model-task pairs")

# ---- 5. Side probe
sd = pd.read_csv("knowledge_side_ssl.csv")
sd["cond"] = sd.model.str.extract(r"^\w+?_(.+)_L3_")[0]
print("== side\n", sd.groupby("cond").K7_side_auroc.agg(["mean", "std", "count"]).round(3))
n, nl = 375, 136
from sklearn.metrics import roc_auc_score  # noqa
# DeLong-free: Hanley-McNeil SE for AUROC 0.6 at these class sizes
A = 0.6; q1 = A / (2 - A); q2 = 2 * A**2 / (1 + A)
se = np.sqrt((A * (1 - A) + (nl - 1) * (q1 - A**2) + (n - nl - 1) * (q2 - A**2)) / (nl * (n - nl)))
print(f"Hanley-McNeil SE at AUROC 0.6: {se:.3f}")

# ---- 6. Expert checks with Wilson 95% CIs
e = pd.read_csv("expert_checks.csv")
N = int(e.n.iloc[0])
for col in ["wrong_side_pct", "incomplete_lungs_pct", "typ_flagged_pct", "read_change_any_pct",
            "read_change_Cardiomegaly_pct"]:
    lo, hi = wilson(e[col] / 100, N)
    e[col + "_ci"] = [f"{100*a:.1f}–{100*b:.1f}" for a, b in zip(lo, hi)]
lo, hi = wilson(e.cm_status_change_per1000 / 1000, N)
e["cm_change_ci"] = [f"{1000*a:.0f}–{1000*b:.0f}" for a, b in zip(lo, hi)]
cols = ["condition", "wrong_side_pct", "wrong_side_pct_ci", "abs_dctr", "cm_status_change_per1000", "cm_change_ci",
        "incomplete_lungs_pct", "incomplete_lungs_pct_ci", "typ_auroc", "typ_flagged_pct", "ae_auroc",
        "read_change_any_pct", "read_change_any_pct_ci", "read_change_Cardiomegaly_pct"]
print("== expert\n", e[cols].round(3).to_string()); e[cols].to_csv(f"{OUT}/final_expert.csv", index=False)

# typicality AUROC CI by bootstrap over films (per-image file)
pi = pd.read_csv("expert_checks_per_image.csv")
base = pi[pi.condition == "L0"].set_index("name").typ
rng = np.random.default_rng(0)
names = base.index.values
for cnd in ["L1", "L2", "L3", "flip", "jit08", "crop20", "gamma"]:
    t = pi[pi.condition == cnd].set_index("name").typ.reindex(names).values
    b0 = base.values
    vals = []
    for _ in range(1000):
        i = rng.integers(0, len(names), len(names))
        vals.append(roc_auc_score(np.r_[np.zeros(len(i)), np.ones(len(i))], np.r_[b0[i], t[i]]))
    print(f"typ AUROC {cnd}: {roc_auc_score(np.r_[np.zeros(len(b0)), np.ones(len(t))], np.r_[b0, t]):.3f} "
          f"[{np.quantile(vals, .025):.3f}, {np.quantile(vals, .975):.3f}]")

# ---- 7. Downstream AUROC overview by method/condition (no-budget, SAE)
a = pd.read_csv("auroc.csv")
a = a[a.budget.isna() & (a.stem == "sae")]
ov = a.groupby(["method", "condition", "seed"]).auroc.mean().groupby(["method", "condition"]).agg(["mean", "std", "count"])
print("== downstream\n", ov.round(3).to_string())
