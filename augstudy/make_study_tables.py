"""Write LaTeX result tables for study_main.tex from outputs/results/summary + raw CSVs (no hand-typed numbers)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, ".")
import config as C

R = C.RESULTS_DIR
T = Path(sys.argv[1])          # paper tables dir
TASKS = ["iu_cardiomegaly", "iu_opacity", "iu_atelectasis", "sz_tb", "mg_tb", "js_nodule"]
HEAD = "Cardiomeg. & Opacity & Atelect. & Shenzhen TB & Montg. TB$^\\dagger$ & JSRT nod. & Mean"
NAMES = {"none": "L0 none", "v3": "L0 + AE-bank views", "fa-devries": "L0 + extrapolation", "fa-mochi":
         "L0 + extrap. + MoCHi", "safe": "L1 light", "moderate": "L2 moderate", "standard": "L3 full",
         "cacl-L2-noknow": "L2 + CA-CL", "cacl-L3-noknow": "L3 + CA-CL", "cacl-L2-full": "L2 + CA-CL + Know",
         "cacl-L3-full": "L3 + CA-CL + Know", "cacl-L2-nocorrect": "L2: Know + Discount",
         "cacl-L3-nocorrect": "L3: Know + Discount", "cacl-L2-nodiscount": "L2: Know + Correct",
         "cacl-L3-nodiscount": "L3: Know + Correct"}

d = pd.read_csv(R / "auroc.csv").drop_duplicates(["run", "task"], keep="last")
d = d[d.run.str.contains("_e100_s")]
d["cond"] = d.run.str.extract(r"^[a-z]+_(.+)_L3_sae_e100_s\d$")[0]
d["seed"] = d.run.str.extract(r"_s(\d)$")[0].astype(int)


def piv(sub, idx):
    p = sub.pivot_table(index=idx, columns="task", values="auroc")[TASKS]
    p["mean"] = p.mean(1)
    return p


def bold_best(df, cols):
    out = df.copy().astype(object)
    for c in cols:
        v = df[c].astype(float)
        for i in df.index:
            s = f"{v[i]:.3f}"
            out.loc[i, c] = f"\\textbf{{{s}}}" if v[i] == v.max() else s
    return out


def write(name, caption, label, colspec, header, body):
    (T / f"{name}.tex").write_text(
        "\\begin{table}[t]\n\\centering\\footnotesize\n"
        f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\setlength{{\\tabcolsep}}{{3pt}}\n"
        f"\\resizebox{{\\textwidth}}{{!}}{{%\n\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{header} \\\\\n\\midrule\n" + body +
        "\\bottomrule\n\\end{tabular}}\n\\end{table}\n")


# ---- levels: SimCLR 3 seeds mean ± sd, plus 3-framework seed-0 mean
lv = ["none", "safe", "moderate", "standard"]
sim = d[(d.method == "simclr") & d.cond.isin(lv)]
g = sim.pivot_table(index=["cond", "seed"], columns="task", values="auroc")[TASKS]
g["mean"] = g.mean(1)
m, sd = g.groupby(level=0).mean(), g.groupby(level=0).std()
fw = piv(d[(d.seed == 0) & d.cond.isin(lv)], "cond")["mean"]
body = ""
for c in lv:
    cells = []
    for t in TASKS + ["mean"]:
        s = f"{m.loc[c, t]:.3f}\\,$\\pm$\\,{sd.loc[c, t]:.3f}"
        cells.append(f"\\textbf{{{s}}}" if m.loc[c, t] == m[t].max() else s)
    body += f"{NAMES[c]} & " + " & ".join(cells) + f" & {fw[c]:.3f} \\\\\n"
write("study_levels", "Downstream linear-probe AUROC by augmentation level. SimCLR, mean $\\pm$ s.d. over three seeds; "
      "last column: mean over the six tasks and over SimCLR, MoCo and BYOL (seed 0). Best per column in bold. "
      "$^\\dagger$External hospital: probe trained on Shenzhen, tested on Montgomery.", "tab:levels",
      "l" + "c" * 8, "Level & " + HEAD + " & 3 frameworks", body)

# ---- confidence audit
rows = ""
for tag, lab in (("", "clean-trained"), ("_L1", "L1-trained")):
    c = pd.read_csv(R / f"clinical_confidence{tag}.csv")
    a = c.pivot_table(index="level", columns="task", values="auroc_aug")
    g2 = c.groupby("level")
    for L in ["L0", "L1", "L2", "L3"]:
        rows += (f"{lab if L == 'L0' else ''} & {L} & " +
                 " & ".join(f"{a.loc[L, t]:.3f}" for t in ["iu_cardiomegaly", "iu_opacity", "iu_atelectasis", "sz_tb", "js_nodule"]) +
                 f" & {g2.true_conf_drop.mean()[L]:.3f} & {100 * g2.decision_flip.mean()[L]:.1f} & {g2.ece_aug.mean()[L]:.3f} \\\\\n")
    if tag == "":
        rows += "\\midrule\n"
write("study_confidence", "Reference-classifier audit (DenseNet-121, ten views per test image). AUROC on augmented views; "
      "confidence drop of the true class, decision changes (\\%, Youden threshold from clean validation data) and "
      "expected calibration error, averaged over the five tasks. Top: references trained on clean radiographs; "
      "bottom: references trained with L1 augmentation, so that only implausibility beyond normal acquisition "
      "variation is measured.", "tab:confidence", "llcccccccc",
      "Reference & Level & Cardiomeg. & Opacity & Atelect. & Shenzhen TB & JSRT nod. & Conf. drop & Flips (\\%) & ECE", rows)

# ---- CA-CL vs plain
ca = ["moderate", "cacl-L2-noknow", "standard", "cacl-L3-noknow"]
sim = d[(d.method == "simclr") & d.cond.isin(ca)]
g = sim.pivot_table(index=["cond", "seed"], columns="task", values="auroc")[TASKS]
g["mean"] = g.mean(1)
m, sd = g.groupby(level=0).mean(), g.groupby(level=0).std()
f0 = d[(d.seed == 0) & d.cond.isin(ca)].pivot_table(index=["cond", "method"], columns="task", values="auroc")[TASKS]
f0["mean"] = f0.mean(1)
body = ""
for c in ca:
    cells = [f"{m.loc[c, t]:.3f}\\,$\\pm$\\,{sd.loc[c, t]:.3f}" for t in TASKS + ["mean"]]
    body += f"{NAMES[c]} & " + " & ".join(cells) + " & " + " & ".join(
        f"{f0.loc[(c, mm), 'mean']:.3f} / {f0.loc[(c, mm), 'mg_tb']:.3f}" for mm in ["moco", "byol"]) + " \\\\\n"
    if c == "cacl-L2-noknow":
        body += "\\midrule\n"
write("study_cacl", "Clinically-aware contrastive learning (CA-CL: Correct + Discount) against the plain level. "
      "Columns 2--8: SimCLR, mean $\\pm$ s.d. over three seeds. Last two columns: MoCo and BYOL, seed 0, mean AUROC "
      "over the six tasks / external Montgomery AUROC.", "tab:cacl", "l" + "c" * 9,
      "Model & " + HEAD + " & MoCo & BYOL", body)

# ---- ablation
ab = ["cacl-L2-full", "cacl-L2-noknow", "cacl-L2-nocorrect", "cacl-L2-nodiscount",
      "cacl-L3-full", "cacl-L3-noknow", "cacl-L3-nocorrect", "cacl-L3-nodiscount"]
p = piv(d[(d.seed == 0) & (d.method == "simclr") & d.cond.isin(ab)], "cond").loc[ab]
body = ""
for c in ab:
    body += f"{NAMES[c]} & " + " & ".join(f"{p.loc[c, t]:.3f}" for t in TASKS + ["mean"]) + " \\\\\n"
    if c == "cacl-L2-nodiscount":
        body += "\\midrule\n"
write("study_ablation", "Ablation of the three steps (SimCLR, seed 0). Each row removes one step from the model with "
      "all three; ``CA-CL'' is the model without the validity head (Know).", "tab:ablation", "l" + "c" * 7,
      "Model & " + HEAD, body)

# ---- feature augmentation
fa = ["none", "v3", "fa-devries", "fa-mochi"]
p = piv(d[(d.seed == 0) & (d.method == "simclr") & d.cond.isin(fa)], "cond").loc[fa]
b = bold_best(p, TASKS + ["mean"])
body = "".join(f"{NAMES[c]} & " + " & ".join(b.loc[c, t] for t in TASKS + ["mean"]) + " \\\\\n" for c in fa)
write("study_featureaug", "L0 techniques: views made in feature space, with no image augmentation (SimCLR, seed 0).",
      "tab:featureaug", "l" + "c" * 7, "Technique & " + HEAD, body)

# ---- acquisition (NIH)
a = pd.read_csv(R / "acquisition.csv").drop_duplicates(["run", "task", "subset"], keep="last")
a = a[a.run.str.endswith("_s0")]
a["cond"] = a.run.str.extract(r"^[a-z]+_(.+)_L3_sae_e100_s\d$")[0]
order = ["none", "v3", "safe", "moderate", "standard", "cacl-L2-noknow", "cacl-L3-noknow"]
a = a[a.cond.isin(order) & a.run.str.split("_").str[0].isin(["simclr", "moco", "byol"])]
au = a.pivot_table(index="cond", columns=["task", "subset"], values="auroc").loc[order]
ex = a[a.subset == "all"].pivot_table(index="cond", columns="task", values="ap_normal_excess").loc[order]
body = ""
for c in order:
    body += (f"{NAMES[c]} & " + " & ".join(f"{au.loc[c, (t, s)]:.3f}" for t in ("cardiomegaly", "effusion")
                                             for s in ("AP", "PA", "all")) +
             f" & {ex.loc[c, 'cardiomegaly']:+.3f} & {ex.loc[c, 'effusion']:+.3f} & {au.loc[c, ('view', 'all')]:.3f} \\\\\n")
write("study_acquisition", "Real acquisition variation on NIH ChestX-ray14 (evaluation only; 1,300 held-out test films, "
      "541 AP and 759 PA). Linear-probe AUROC on AP and PA films, the excess probability given to AP normals over "
      "PA normals, and AUROC of an AP-versus-PA probe. Mean over SimCLR, MoCo and BYOL (seed 0).",
      "tab:acquisition", "lccccccccc",
      "& \\multicolumn{3}{c}{Cardiomegaly} & \\multicolumn{3}{c}{Effusion} & \\multicolumn{2}{c}{AP-normal excess} & View \\\\\n"
      "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-9}\nModel & AP & PA & All & AP & PA & All & Card. & Eff. & AP vs PA", body)
print("tables written")
