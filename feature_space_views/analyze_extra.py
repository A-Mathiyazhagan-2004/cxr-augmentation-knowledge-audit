import pandas as pd, numpy as np
from scipy.stats import wilcoxon
d=pd.read_csv("outputs/results/auroc_extra.csv")
d=d[d.seed==0]
pm=d.groupby(["task","method","condition"]).auroc.mean().unstack("condition")
pm["diff"]=pm["v3+safe"]-pm["safe"]
t=pm.groupby("task").agg(safe=("safe","mean"),prop=("v3+safe","mean"),diff=("diff","mean"),wins=("diff",lambda x:(x>0).sum()))
print(t.sort_values("diff",ascending=False).round(4).to_string())
b=d[d.task!="multilabel14"].groupby(["method","condition"]).auroc.mean().unstack()
x=b["v3+safe"]-b["safe"]; print("14-finding binary mean per framework diff:",x.round(4).to_dict(),"mean",round(x.mean(),4),"p",round(wilcoxon(x).pvalue,3))
a=pd.read_csv("outputs/results/auroc.csv")
a=a[a.run.str.contains("_e20_")&~a.run.str.contains("stem-")&a.budget.isin([100,300,600])&(a.seed==1)].drop_duplicates(["run","task","budget"],keep="last")
print(a[a.condition.isin(["safe","v3+safe"])].groupby(["method","condition"]).auroc.mean().unstack().round(4))
