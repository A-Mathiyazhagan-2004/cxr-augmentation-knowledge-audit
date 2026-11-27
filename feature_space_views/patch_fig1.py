p = "make_fig1.py"
s = open(p).read()
reps = [
    ('panel(50, 55, "(b) Loss-specific branches (joint fine-tuning)")',
     'panel(50, 55, "(b) Members adapted on small data (stages 1-2 frozen)")'),
    ('box(50, 42, 15, 8, "Curated train split\\n4,763 images", "data")',
     'box(50, 42, 15, 8, "Curated train split\\n4,763 images\\n(no labels)", "data")'),
    ('enumerate([("Cosine", 0), ("SSIM", 1), ("NMI", 2), ("Edge", 3)])',
     'enumerate([("High-pass", 0), ("Low-pass", 1), ("CLAHE", 2), ("Masked", 3)])'),
    ('''ax.text(88.5, 41.6, r"$\\mathcal{L}^{(k)}=\\mathcal{L}_{base}+\\lambda_k\\mathcal{L}_k"
        r"+\\lambda_{rep}\\mathcal{L}_{rep}+\\lambda_{div}\\,\\mathrm{mean}_j[\\mathrm{CKA}(F_k,F_j)-\\tau]_+$",''',
     '''ax.text(88.5, 41.6, "each member reconstructs its own target $t_k(x)$; only stages 3-4 + decoder train",'''),
    ('panel(1, 35, "(c) Positive views during SSL pretraining (v3+safe)")',
     'panel(1, 35, "(c) Positive views during SSL pretraining")'),
    ('"Frozen bank\\n(level-3 encoders)\\nbase, cosine, SSIM,\\nNMI, edge\\n',
     '"Frozen bank\\n(level-3 encoders)\\nbase, high-pass,\\nlow-pass, CLAHE,\\nmasked\\n'),
    ('"Logistic-regression probe\\n100 / 300 / 600 labels per class\\n→ test AUROC"',
     '"Logistic-regression probe\\n10 - 600 labels per class\\n→ test AUROC"'),
]
for a, b in reps:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
open(p, "w").write(s)
print("fig1 patched")
