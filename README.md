# What does augmentation teach a chest radiograph model to accept as normal?

Code and results for the study *"What does augmentation teach a chest radiograph model to accept as normal?
A clinical-knowledge audit of contrastive learning from no augmentation to full augmentation"*
(manuscript in preparation for *Computers in Biology and Medicine*).

The study trains SimCLR, MoCo v2 and BYOL encoders on chest radiographs with four augmentation levels
(L0 none, L1 light, L2 moderate, L3 full natural-image recipe) and asks two questions:

1. **How clinically faithful are the augmented views?** Lesion survival, lung-field coverage and left-right
   reversal measured exactly with pixel tracking, and reference-classifier confidence.
2. **What does the trained model learn to accept as a normal film?** Nearest-neighbour typicality of mirrored,
   non-diagnostic and cropped films, leave-one-operation-out training, abstention on degraded films, grounding of
   disease calls, and independent expert-model checks (TorchXRayVision).

## Repository layout

| Path | Contents |
|---|---|
| `augstudy/` | Main study code |
| `augstudy/levels.py` | Augmentation levels L0-L3 and single operations, with exact pixel tracking |
| `augstudy/pretrain_ssl.py` | SimCLR / MoCo v2 / BYOL pretraining (Lightly), all levels, CA-CL, feature augmentation, leave-one-operation-out conditions |
| `augstudy/cacl.py` | Clinically-aware contrastive learning (anatomical alignment + pair discounting) |
| `augstudy/feataug.py` | L0 feature-space augmentation (extrapolation, hard-negative mixing) |
| `augstudy/train_bank.py` | Autoencoder bank used as the frozen stem and for L0 feature-space views |
| `augstudy/evaluate.py`, `eval_budgets.py` | Linear probes, AUROC with bootstrap CIs, label budgets |
| `augstudy/evaluate_clinical.py` | Clinical audit of the views (lesions, lungs, laterality, reference confidence) |
| `augstudy/train_reference.py` | Supervised DenseNet-121 reference classifiers per level |
| `augstudy/evaluate_acquisition.py` | NIH ChestX-ray14 AP/PA evaluation |
| `augstudy/knowledge_audit.py` | Knowledge audit K1-K4, K6 (typicality, linear detectability, grounding, weights/CKA) |
| `augstudy/knowledge_extra.py` | Lesion-side probe, stress tests, abstention on degraded films |
| `augstudy/expert_checks.py` | Independent TorchXRayVision checks (heart side, CTR, lung field, typicality, read changes) |
| `augstudy/make_study_tables.py`, `analyze_study.py`, `stats.py`, `fig_label_eff.py` | Tables, statistics (DeLong, bootstrap), figures |
| `augstudy/analysis/` | Final summary tables, framework-level summaries, scripts that build the blinded rating set |
| `augstudy/run_*.sh` | The exact run queues used (phases 2-7) |
| `augstudy/outputs/results/` | All result tables (CSV) and per-image test predictions (NPZ) |
| `augstudy/outputs/results/summary/` | Summary tables used in the manuscript |
| `augstudy/outputs/logs/` | Training and evaluation logs of every run |
| `feature_space_views/` | Earlier stage of the project: feature-space views from a bank of loss-specific autoencoders (code, results, logs) |

Not included: model checkpoints (about 3.5 GB), cached image arrays, and the datasets themselves.

## Data

All datasets are public and must be downloaded from their providers:

- Indiana University chest X-ray collection (Demner-Fushman et al., 2016)
- Shenzhen and Montgomery County tuberculosis sets (Jaeger et al., 2014), including the Shenzhen lesion masks and Montgomery lung masks
- JSRT (Shiraishi et al., 2000)
- NIH ChestX-ray14 (Wang et al., 2017), used for evaluation only

Set `CXR_DATA_ROOT` to the folder that contains them (default `/mnt/f`). Expected layout (see `augstudy/common.py`):

```
$CXR_DATA_ROOT/Indiana University CXR/images/images_normalized, indiana_reports.csv, indiana_projections.csv
$CXR_DATA_ROOT/Shenzhen Hospital CXR Set/CXR_png, Annotations/masks
$CXR_DATA_ROOT/Montgomery County CXR Set/MontgomerySet/CXR_png, ManualMask
$CXR_DATA_ROOT/JSRT/images/images, jsrt_metadata.csv
$CXR_DATA_ROOT/NIH dataset, NIH_front_1000
```

## Setup

Python 3.12 with a CUDA GPU.

```bash
pip install -r requirements.txt
```

## Reproducing the study

From `augstudy/`, with `PY` pointing at your Python interpreter if it is not `python`:

```bash
bash run_study.sh      # autoencoder stem, pretraining at all levels, evaluation
bash run_phase2.sh     # ... later phases as listed in the scripts
bash run_phase7.sh     # expert-model checks
python analysis/summary_tables.py
```

Each queue writes a log per step to `outputs/logs/` and skips steps already marked done.

## License

MIT, see `LICENSE`. The datasets keep their own licenses.
