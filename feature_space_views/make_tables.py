"""Build LaTeX result tables from outputs/results/auroc.csv (final experiment, 20-epoch runs).

Conditions: standard, safe, proposed (= v3+safe operator on the loss-specific bank, condition "v3+safe").
Statistics are computed per TRAINED MODEL (framework, seed): its AUROC is averaged over the
three tasks x three label budgets, and paired models are compared with a Wilcoxon signed-rank test.
"""
import pathlib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

OUT = pathlib.Path(__import__("os").environ.get("PAPER_DIR", "paper") + "/tables")
OUT.mkdir(exist_ok=True)
PROP = "v3+safe"
df = pd.read_csv("outputs/results/auroc.csv")
df = df[df.run.str.contains("_e20_") & ~df.run.str.contains("_stem-") & df.budget.isin([100, 300, 600])]
df = df.drop_duplicates(["run", "task", "budget"], keep="last")
df = df[df.condition.isin(["standard", "safe", PROP])]
M = [("simclr", "SimCLR"), ("moco", "MoCo v2"), ("byol", "BYOL"), ("simsiam", "SimSiam"),
     ("barlow", "Barlow Twins"), ("vicreg", "VICReg"), ("dino", "DINO")]
CND = [("standard", "Standard"), ("safe", "Safe"), (PROP, "Proposed")]
PM = r" $\pm$ "

# one number per trained model: mean over tasks x budgets (only complete models, 9 cells)
per_model = (df.groupby(["method", "condition", "seed"]).auroc.agg(["mean", "count"]).reset_index())
per_model = per_model[per_model["count"] == 9]


def mark(vals, txts):
    order = sorted([i for i, v in enumerate(vals) if v is not None], key=lambda i: -vals[i])
    if order:
        txts[order[0]] = r"\textbf{" + txts[order[0]] + "}"
    if len(order) > 1:
        txts[order[1]] = r"\underline{" + txts[order[1]] + "}"
    return txts


def cell(v):
    if len(v) == 0:
        return None, "--"
    if len(v) == 1:
        return float(v.mean()), f"{v.mean():.3f}"
    return float(v.mean()), f"{v.mean():.3f}{PM}{v.std(ddof=1):.3f}"


rows, diffs, colmeans = [], [], {c: [] for c, _ in CND}
for m, mn in M:
    g = per_model[per_model.method == m]
    vals, txts = zip(*[cell(g[g.condition == c]["mean"]) for c, _ in CND])
    for (c, _), v in zip(CND, vals):
        if v is not None:
            colmeans[c].append(v)
    a = g[g.condition == PROP].set_index("seed")["mean"]
    b = g[g.condition == "safe"].set_index("seed")["mean"]
    s = a.index.intersection(b.index)
    d = list(a[s] - b[s])
    diffs += d
    dt = "--" if not d else f"{np.mean(d):+.3f}"
    rows.append(f"{mn} & " + " & ".join(mark(list(vals), list(txts))) + f" & {dt}" + r"\\")
mv = [np.mean(colmeans[c]) if colmeans[c] else None for c, _ in CND]
mt = mark(mv, [f"{v:.3f}" if v is not None else "--" for v in mv])
pstr = ""
if len(diffs) >= 6:
    p = wilcoxon(diffs).pvalue
    wins = sum(x > 0 for x in diffs)
    pstr = (rf" Proposed vs.\ safe over {len(diffs)} paired (framework, seed) models: mean difference "
            rf"{np.mean(diffs):+.4f}, {wins}/{len(diffs)} models improved, Wilcoxon $p={p:.3g}$.")
    print(f"PROPOSED-SAFE n={len(diffs)} mean={np.mean(diffs):+.4f} wins={wins} p={p:.4g}")
cap = (r"Test AUROC of each framework, averaged over three findings and three label budgets "
       r"(100, 300, 600 per class); mean $\pm$ s.d. over three seeds for safe and proposed, one seed for standard. "
       r"Best per row in bold, second underlined; $\Delta$ = proposed $-$ safe, paired by seed." + pstr)
tex = [r"\begin{table}[t]", r"\centering", r"\small", rf"\caption{{{cap}}}", r"\label{tab:main}",
       r"\begin{tabular}{lcccc}", r"\toprule",
       "Framework & " + " & ".join(n for _, n in CND) + r" & $\Delta$\\", r"\midrule", *rows, r"\midrule",
       "Mean & " + " & ".join(mt) + f" & {np.mean(diffs):+.3f}" * bool(diffs) + ("" if diffs else " & --") + r"\\",
       r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "main.tex").write_text("\n".join(tex) + "\n")

# per task and budget, averaged over frameworks and seeds
rows = []
for t, tn in [("effusion", "Effusion"), ("cardiomegaly", "Cardiomegaly"), ("pneumothorax", "Pneumothorax")]:
    for b in [100, 300, 600]:
        g = df[(df.task == t) & (df.budget == b)]
        vals = [float(g[g.condition == c].auroc.mean()) if len(g[g.condition == c]) else None for c, _ in CND]
        txt = mark(vals, [f"{v:.3f}" if v is not None else "--" for v in vals])
        rows.append(f"{tn if b == 100 else ''} & {b} & " + " & ".join(txt) + r"\\")
tex = [r"\begin{table}[t]", r"\centering", r"\small",
       r"\caption{Test AUROC averaged over the seven frameworks (and over seeds where available) for each finding "
       r"and label budget (labelled images per class). Best per row in bold, second underlined.}",
       r"\label{tab:tasks}", r"\begin{tabular}{llccc}", r"\toprule",
       "Finding & Labels & " + " & ".join(n for _, n in CND) + r"\\", r"\midrule", *rows,
       r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "tasks.tex").write_text("\n".join(tex) + "\n")
print((OUT / "main.tex").read_text())
print((OUT / "tasks.tex").read_text())
