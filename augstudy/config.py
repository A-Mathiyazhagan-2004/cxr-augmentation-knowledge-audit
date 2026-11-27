"""
Central configuration for the v2 pipeline. Edit paths here only.

Run order (from WSL, inside this folder) -- see README.md for the full matrix:
    python train_bank.py --tag base_only        # 1. base SAE on the clean split (once)
    python train_bank.py --tag v2               # 2. v2 bank: lambda_k=0.3, +div, +rep
    python train_bank.py --tag v1clean --lambda-k 0.01 --lambda-div 0 --lambda-rep 0
    python pretrain_ssl.py --method simclr --condition v2 --seed 0
    python evaluate.py     --method simclr --condition v2 --seed 0
    python analysis.py
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
DATA_ROOT    = Path(os.environ.get("CXR_DATA_ROOT", "/mnt/f"))
DATASET_ROOT = DATA_ROOT     # full NIH ChestX-ray14 (112,120 images)
PARTIAL_ROOT = DATA_ROOT / "NIH_front_1000"  # partial dataset: train/ (5,267) + test/ (1,300), patient-disjoint
V1_DIR       = DATA_ROOT / "NIH_SAE_outputs" # original v1 checkpoints (reference only)
OUT_DIR      = Path(__file__).resolve().parent / "outputs"
BANKS_DIR    = OUT_DIR / "banks"               # banks/base_sae.pt, banks/<tag>/sae_<branch>.pt
SSL_DIR      = OUT_DIR / "ssl"
RESULTS_DIR  = OUT_DIR / "results"
FIG_DIR      = OUT_DIR / "figures"
CACHE_DIR    = OUT_DIR / "cache"

# ---------------------------------------------------------------- data
IMAGE_SIZE        = 128
SPLIT_SEED        = 42
# Protocol:
#   test  = PARTIAL_ROOT/test (1,300 images). Its patients are excluded from ALL training.
#   val   = 10% of PARTIAL_ROOT/train patients (probe model selection only).
#   base SAE  = whole NIH dataset minus test and val patients.
#   branches  = PARTIAL_ROOT/train minus val patients.
#   SSL pool  = PRETRAIN_POOL images sampled from the base-SAE pool.
#   probe train = PARTIAL_ROOT/train minus val patients, LABEL_BUDGETS per class.
PRETRAIN_POOL     = None
VAL_PATIENT_FRAC  = 0.10
VAL_PER_CLASS     = 500
DOWNSTREAM_TASKS  = ["iu_cardiomegaly", "iu_opacity", "iu_atelectasis", "sz_tb", "mg_tb", "js_nodule"]
IU_TERMS          = {"iu_cardiomegaly": "Cardiomegaly", "iu_opacity": "Opacity",
                     "iu_atelectasis": "Pulmonary Atelectasis", "iu_effusion": "Pleural Effusion"}
SECONDARY_TASKS   = ["iu_effusion"]   # only 18 test positives: reported in the appendix
PRETRAIN_DS       = ["iu", "sz"]      # unlabeled pretraining pool (train split only)
POS_SINGLE_LABEL  = False   # True: positives must carry ONLY the positive label
LABEL_BUDGETS     = [None]          # None = all labelled train images   # labelled training images per class (partial train has ~700/class)
SEEDS             = [0, 1, 2]

# ---------------------------------------------------------------- SAE / bank
LATENT_CHANNELS   = 128
FEATURE_WEIGHT    = 1.0     # lambda_f
SPARSITY_WEIGHT   = 0.0     # beta, L1 on bottleneck activations (v1 had no sparsity term -- see README)
BASE_EPOCHS       = 200   # small pool (3.1k images)
BRANCH_EPOCHS     = 60
BANK_BATCH        = 32
BANK_LR_BASE      = 1e-3
BANK_LR_BRANCH    = 3e-4
BRANCHES          = ["cosine", "ssim", "nmi", "epi"]
LAMBDA_K          = 0.3     # weight of each branch-specific loss (v1: 0.01)
LAMBDA_DIV        = 0.3     # inter-branch diversity (linear CKA)
DIV_TARGET        = 0.8     # tau: only CKA above tau is penalised, relu(CKA - tau); 0 = minimise CKA outright
                            # (untargeted run collapsed CKA to ~0.03: branches unrelated, mixing meaningless)
LAMBDA_REP        = 0.1     # inter-image repulsion
REP_TYPE          = "uniformity"   # "uniformity" | "hinge"
REP_T             = 2.0
REP_MARGIN        = 0.2
REP_EMA           = 0.99    # running mean used to centre bottleneck codes (NOT batch mean)
INIT_NOISE        = 0.0     # optional relative Gaussian perturbation of branch weights at init
FEATURE_LEVEL     = 3       # 1..4 ; level 3 = 128x16x16
MI_BINS, MI_SAMPLES, MI_BANDWIDTH = 32, 256, 0.05

# ---------------------------------------------------------------- view operator
MIX_ALPHA         = 0.5     # Dirichlet concentration for within-image branch mixing; 0 = no mixing (pick 2 branches)
CHANNEL_DROP      = 0.0     # optional channel dropout on views
FEAT_GLOBAL_CROP  = (0.8, 1.0)   # spatial crops of feature maps (DINO global crops)
FEAT_LOCAL_CROP   = (0.3, 0.6)   # DINO local crops
TEST_STEM         = "base"  # test-time input for EVERY condition: frozen base encoder ("mean" = ablation)

# ---------------------------------------------------------------- SSL
SSL_EPOCHS        = 100
SSL_BATCH         = 128
SSL_LR            = 1e-3
SSL_WD            = 1e-6
NUM_WORKERS       = 4
EMBED_DIM         = 512

for d in (OUT_DIR, BANKS_DIR, SSL_DIR, RESULTS_DIR, FIG_DIR, CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)
