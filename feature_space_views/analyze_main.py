import pandas as pd, numpy as np
from scipy.stats import wilcoxon
a=pd.read_csv("outputs/results/auroc.csv")
a=a[a.run.str.contains("_e20_")&~a.run.str.contains("stem-")&a.budget.isin([100,300,600])].drop_duplicates(["run","task","budget"],keep="last")
a=a[a.condition.isin(["safe","v3+safe","standard"])]
def paired(df,label):
    p=df.groupby(["method","seed","condition"]).auroc.mean().unstack()
    p=p.dropna(subset=["safe","v3+safe"]); d=p["v3+safe"]-p["safe"]
    print(f"{label:14s} n={len(d)} safe={p.safe.mean():.4f} prop={p['v3+safe'].mean():.4f} diff={d.mean():+.4f} wins={(d>0).sum()}/{len(d)} p={wilcoxon(d).pvalue:.4f}")
    return p
p=paired(a,"ALL 3 tasks")
for t in ["effusion","cardiomegaly","pneumothorax"]: paired(a[a.task==t],t)
for b in [100,300,600]: paired(a[a.budget==b],f"budget {b}")
print((p["v3+safe"]-p["safe"]).unstack("seed").round(4))
s=a[a.condition=="standard"].groupby("method").auroc.mean(); print("standard s0:",s.round(4).to_dict())
q=a[a.seed==0].groupby(["method","condition"]).auroc.mean().unstack()
q=q.dropna(subset=["standard"]); print("s0 safe-standard:",(q.safe-q.standard).round(4).to_dict())
# val
v=a.groupby(["method","seed","condition"]).val_auroc.mean().unstack().dropna(subset=["safe","v3+safe"])
dv=v["v3+safe"]-v["safe"]; print(f"VAL diff={dv.mean():+.4f} wins={(dv>0).sum()}/{len(dv)} p={wilcoxon(dv).pvalue:.4f}")
