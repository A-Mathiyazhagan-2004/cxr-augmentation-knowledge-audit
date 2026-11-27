import os
import pandas as pd
os.chdir(__import__("pathlib").Path(__file__).resolve().parents[1] / "outputs" / "results")
a = pd.read_csv("auroc.csv")
print(sorted(a.task.unique()))
T6 = ["iu_cardiomegaly", "iu_opacity", "iu_atelectasis", "sz_tb", "mg_tb", "js_nodule"]
a = a[a.budget.isna() & (a.stem == "sae") & a.task.isin(T6)]
a = a.drop_duplicates(["run", "task"], keep="last")
a["condition"] = a.run.str.extract(r"^\w+?_(.+)_L3_sae")[0]
print(sorted(a.condition.unique()))
m = a.groupby(["method", "condition", "seed"]).auroc.mean().rename("mean6")
mg = a[a.task == "mg_tb"].set_index(["method", "condition", "seed"]).auroc.rename("mg")
d = pd.concat([m, mg], axis=1).reset_index()
s = d.groupby(["method", "condition"]).agg(mean6=("mean6", "mean"), sd6=("mean6", "std"), mg=("mg", "mean"),
                                           sdmg=("mg", "std"), n=("seed", "count")).round(3)
print(s.to_string())
lv = d[d.condition.isin(["none", "safe", "moderate", "standard"])].groupby(["condition", "method"]).mean6.mean()
print(lv.groupby("condition").mean().round(3))
# per task, 3 seeds, LOO vs standard vs none
p = a[(a.method == "simclr") & a.condition.isin(["none", "standard", "standard-noflip", "standard-nojit",
                                                     "standard-nocrop", "standard-noblur"])]
print(p.groupby(["condition", "task"]).auroc.mean().unstack().round(3).to_string())
