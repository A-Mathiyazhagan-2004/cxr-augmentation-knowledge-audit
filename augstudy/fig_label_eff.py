"""Label-efficiency figure: mean AUROC over the six tasks vs labelled images per class (SimCLR, 3 seeds)."""
import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C

OUTDIR = sys.argv[1]
TASKS = ["iu_cardiomegaly", "iu_opacity", "iu_atelectasis", "sz_tb", "mg_tb", "js_nodule"]
d = pd.read_csv(C.RESULTS_DIR / "auroc.csv")
d = d[d.run.str.startswith("simclr_") & d.run.str.contains("_e100_s")]
d["cond"] = d.run.str.extract(r"^simclr_(.+)_L3_sae_e100_s\d$")[0]
d["seed"] = d.run.str.extract(r"_s(\d)$")[0].astype(int)
d["budget"] = [("all" if str(b) in ("None", "nan", "") else str(int(float(b)))) for b in d.budget]
d = d.drop_duplicates(["run", "task", "budget"], keep="last")
B = ["10", "25", "50", "100", "all"]
SER = [("none", "L0 none", "#2a78d6", "-"), ("safe", "L1 light", "#eb6834", "-"),
       ("moderate", "L2 moderate", "#1baf7a", "-"), ("standard", "L3 full", "#eda100", "-"),
       ("cacl-L2-noknow", "L2 + CA-CL", "#1baf7a", "--"), ("cacl-L3-noknow", "L3 + CA-CL", "#eda100", "--")]
mk = {"none": "o", "safe": "s", "moderate": "D", "standard": "^", "cacl-L2-noknow": "D", "cacl-L3-noknow": "^"}

rows = []
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=False)
for ax, tasks, ttl in ((axes[0], TASKS, "Mean of six tasks"), (axes[1], ["mg_tb"], "External hospital (Montgomery TB)")):
    for c, lab, col, ls in SER:
        sub = d[(d.cond == c) & d.task.isin(tasks)]
        per_seed = sub.groupby(["budget", "seed"]).auroc.mean().unstack()
        m = per_seed.mean(1).reindex(B); s = per_seed.std(1).reindex(B)
        x = np.arange(len(B))
        ax.plot(x, m.values, ls, color=col, lw=2, marker=mk[c], ms=6,
                mfc=col if ls == "-" else "white", mec=col, mew=1.6, label=lab)
        ax.fill_between(x, (m - s).values, (m + s).values, color=col, alpha=0.08, lw=0)
        for b in B:
            rows.append({"panel": ttl, "model": lab, "labels_per_class": b, "mean": m[b], "sd": s[b]})
    ax.set_xticks(np.arange(len(B))); ax.set_xticklabels(["10", "25", "50", "100", "All"])
    ax.set_xlabel("Labelled training images per class"); ax.set_title(ttl, fontsize=11, loc="left")
    ax.grid(axis="y", color="#e4e3df", lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#9a9994")
    ax.tick_params(colors="#52514e")
axes[0].set_ylabel("Linear-probe AUROC")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(f"{OUTDIR}/label_efficiency.png", dpi=220, facecolor="white")
fig.savefig(f"{OUTDIR}/label_efficiency.pdf", facecolor="white")
t = pd.DataFrame(rows)
t.to_csv(C.RESULTS_DIR / "summary" / "label_efficiency.csv", index=False)
print(t.pivot_table(index=["panel", "model"], columns="labels_per_class", values="mean")[B].round(3).to_string())
