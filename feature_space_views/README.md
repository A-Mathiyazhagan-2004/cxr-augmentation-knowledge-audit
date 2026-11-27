# Feature-space views v2: implementation

| file | role |
|---|---|
| `config.py` | all paths and hyper-parameters |
| `common.py` | patient-level split + image cache, SAE, the 4 reconstruction losses (ported unchanged from the v1 notebook), linear CKA, repulsion, `FeatureBank` + view operator |
| `train_bank.py` | base SAE on the clean split, then the 4 branches trained **jointly** with diversity + repulsion |
| `pretrain_ssl.py` | SimCLR / MoCo v2 / BYOL / Barlow Twins / DINO (`lightly`) × view conditions |
| `evaluate.py` | linear probe, 100/500/1000 labels per class, AUROC + 95 % bootstrap CI, saves test probabilities |
| `analysis.py` | F2–F8, reconstruction table, effective rank, DeLong + Wilcoxon |
| `stats.py` | bootstrap CI, fast DeLong, Wilcoxon |

## Setup (WSL)
```bash
conda activate llmenv          # has torch 2.9.1 + CUDA
pip install lightly==1.6.1 scikit-learn pandas matplotlib
```

## Run order
```bash
# 1. banks (the base is trained once and shared)
python train_bank.py --tag base_only
python train_bank.py --tag v2
python train_bank.py --tag v1clean --lambda-k 0.01 --lambda-div 0 --lambda-rep 0

# 2. pretraining: 5 methods x 5 conditions x 3 seeds
for m in simclr moco byol barlow dino; do
  for c in standard safe none v1clean v2; do
    for s in 0 1 2; do
      python pretrain_ssl.py --method $m --condition $c --seed $s
    done
  done
done
python pretrain_ssl.py --method simclr --condition v1clean --mix-alpha 0 --seed 0   # exact v1 view operator
python pretrain_ssl.py --method simclr --condition safe --stem pixel --seed 0      # external pixel reference

# 3. evaluation + analysis
python evaluate.py --all
python analysis.py --banks v1clean v2 --ref v2
```
This is 75 SSL runs. Do a pilot first (SimCLR, seed 0, all 5 conditions, `--epochs 30`) and check that v2 beats v1clean before you commit GPU time.

## Ablations (each one is a bank tag and/or a flag)
```bash
python train_bank.py --tag abl_rep0     --lambda-rep 0
python train_bank.py --tag abl_rep0.3   --lambda-rep 0.3
python train_bank.py --tag abl_div0     --lambda-div 0
python train_bank.py --tag abl_div0.1   --lambda-div 0.1
python train_bank.py --tag abl_lk0.01   --lambda-k 0.01
python train_bank.py --tag abl_hinge    --rep-type hinge
python pretrain_ssl.py --method simclr --condition v2 --mix-alpha 0        # no mixing
python pretrain_ssl.py --method simclr --condition v2 --level 2            # feature level 2/4
python pretrain_ssl.py --method simclr --condition v2 --exclude nmi        # leave-one-loss-out
python pretrain_ssl.py --method simclr --condition v2+safe                 # hybrid
python evaluate.py --run simclr_v2_L3_sae_s0 --stem-mode mean              # test-time stem ablation
```
Every bank tag becomes a point in F8 (diversity vs AUROC).

## Design decisions in this code (all differ from v1)
1. **Clean split.** The test set is the official `test_list.txt`. Train and validation are split by patient inside `train_val_list.txt`. The SAE/SSL pool is drawn from train patients only. The v1 base saw 6,898 test-list images, so it is retrained here.
2. **v1 baseline retrained on the clean split** (`v1clean`). Training it jointly with λ_div = λ_rep = 0 is equivalent to independent training.
3. **Repulsion** uses running-mean (EMA) centring plus the uniformity loss. Batch-centring makes the mean pairwise cosine exactly −1/(B−1), so a hinge on it is trivially satisfied (checked numerically).
4. **Diversity** is penalised over all 10 member pairs, not only branch-vs-base. CKA is computed over spatial positions (n = 4096 ≫ p = 128). The base reference uses batch-stat BatchNorm, so CKA = 1 at identical weights.
5. **View operator.** Within-image Dirichlet mixing of the 5 members gives a continuous view distribution instead of 10 fixed pairs. `--mix-alpha 0` restores the v1 operator.
6. **Controlled comparison.** For every condition, test-time input is image → frozen clean base encoder → backbone. Image-augmentation conditions also go through the base encoder, so only the view generator differs.
7. **Evaluation** is a linear probe (logistic regression; C chosen on validation AUROC). Label subsets change with the seed.
