"""Label-efficiency: linear probes with 10/25/50/100 labelled training images per class (key SimCLR models, 3 seeds)."""
import sys
sys.path.insert(0, ".")
import config as C
C.LABEL_BUDGETS = [10, 25, 50, 100]
import evaluate
done = set()
import pandas as pd
if evaluate.RESULTS.exists():
    a = pd.read_csv(evaluate.RESULTS)
    done = set(a[a.budget.astype(str) == "10"].run)
for s in (0, 1, 2):
    for c in ("none", "safe", "moderate", "standard", "cacl-L2-noknow", "cacl-L3-noknow"):
        r = f"simclr_{c}_L3_sae_e100_s{s}"
        if r not in done:
            evaluate.evaluate(r)
print("BUDGETS DONE")
