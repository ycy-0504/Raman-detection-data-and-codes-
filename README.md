# Data, Code, and Trained Models Package

**Manuscript Title:** Covariance-aware Raman detection for chicken embryo sexing using a semi-synthetic allantoic fluid benchmark  
**Journal:** *Computers and Electronics in Agriculture*  
**Authors:** Yucheng Yu¹, Kuan Lu¹, Qiaohua Wang\*, Zesheng Wang, Shijun Li, Quansheng Wang  
**Corresponding Author:** Qiaohua Wang (`wqh@mail.hzau.edu.cn`), College of Engineering, Huazhong Agricultural University, Wuhan 430070, China

---

## 1. Clear Separation of Measured Data vs. Semi-Synthetic Benchmark Outputs

To ensure complete transparency and reproducibility, **measured laboratory data** and **semi-synthetic benchmark outputs** are strictly separated across dedicated directories:

- **Measured Real Data ONLY (zero synthetic targets):**
  - `01_measured_raw_data/` — All 833 raw confocal Raman `.CSV` scans, the 293-egg ELISA table, the 288-egg linked cohort table, the data-cleaning exclusion log, the common wavenumber axis, preprocessed unmodified egg-level spectra, and within-egg repeat residuals.
  - `04_models_and_outputs/01_unmodified_measured_baselines/` — Leave-one-batch-out (LOBO) classification results on **unmodified measured spectra** (`48.3%`–`56.3%` balanced accuracy) and **measured D12 estradiol ELISA** (`98.9%` mean balanced accuracy).
- **Semi-Synthetic Benchmark Outputs (explicitly tagged `*_semisynthetic`):**
  - `04_models_and_outputs/02_linear_covariance_benchmark_semisynthetic/` — Saved 8-fold linear detector weights (`learned_filter_weights.npz`) and per-egg out-of-fold (OOF) predictions across 5 linear models and 14 scenarios.
  - `04_models_and_outputs/03_residual_cnn_v5_benchmark_semisynthetic/` — Saved trained neural weights for all 8 folds × 6 models × 5 random seeds (`cnn_v5_fold_weights.npz`, 483 trainable parameters/seed for the covariance-aware residual CNN), 8-fold nuisance-orthogonal linear detector weights (`cnn_v5_specificity_filter_weights.npz`), fold-specific decoy designs (`cnn_v5_decoy_design.npz`), per-egg OOF predictions (`cnn_v5_oof_predictions.npz`), and all Table 2, Table 3, and Fig. 6–9 metric tables.
  - `04_models_and_outputs/04_high_resolution_cnn_semisynthetic/` — Saved 8-fold × 5-seed weights (`fold_1.npz`–`fold_8.npz`) and OOF predictions for the capacity-matched high-resolution full-spectrum CNN (`5 segments × 291 points`).

---

## 2. Directory Structure

```text
Data submission/
├── README.md                                          # This documentation
├── SHA256SUMS.txt                                     # Complete SHA-256 checksum ledger for all files
├── verify_submission_package.py                       # One-command self-contained verification script (< 3 s)
├── 01_measured_raw_data/                              # [MEASURED DATA ONLY]
│   ├── README_MEASURED_DATA.md                        # Measured data dictionary
│   ├── raw_raman_scans/ycy1 ... ycy8/                 # 833 raw Raman CSV scans (785 linked + 2 dup + 46 unlinked)
│   ├── estradiol_elisa_all_293_with_batches.csv       # 293 D12 ELISA records
│   ├── master_egg_table_288_linked.csv                # 288 Raman-linked eggs (144 F / 144 M)
│   ├── spectrum_file_index_833.csv                    # File index flagging valid scans & cross-egg duplicates
│   ├── data_cleaning_exclusion_log.csv                # Audit log of 5 excluded ELISA rows + 1 duplicate scan pair
│   ├── batch_qc_summary.csv                           # Per-batch QC summary (Table 1)
│   ├── wavenumber_axis_400_1800.csv                   # Common wavenumber axis (400.8614–1799.964 cm^-1)
│   ├── preprocessed_measured_spectra.npz              # Preprocessed egg-level unmodified measured spectra
│   ├── measured_repeat_residuals.npz                  # 748 within-egg repeat residuals (251 multi-scan eggs)
│   └── source_data_audit_and_manifests/               # Original ingestion & SHA-256 manifests
├── 02_protocols_and_splits/                           # [FIXED 8-FOLD SPLITS, PROTOCOLS & RANDOM SEEDS]
│   ├── real_only_protocol.json                        # Unmodified measured-spectra direct classifier protocol
│   ├── protocol.json                                  # Linear benchmark protocol (random_seed = 20260916)
│   ├── cnn_protocol_v5.json                           # v5 residual CNN & ablation protocol (5 seeds, seed = 20260916)
│   ├── high_resolution_protocol.json                  # High-resolution 5x291 full-spectrum CNN protocol
│   ├── split_manifest.json                            # Deterministic 8-fold batch-held-out split indices
│   └── fold_audit.csv                                 # Outer fold sample and multi-scan egg counts
├── 03_code/                                           # [VERBATIM SHA-256-VERIFIED ANALYSIS & MODELING CODE]
│   ├── run_real_data_baseline.m                       # MATLAB preprocessing & initial real-data baseline
│   ├── run_real_only.py                               # Direct kernel-ridge baselines on unmodified spectra
│   ├── run_systematic.py                              # Repeat-residual extraction & 5 linear detectors
│   ├── run_physics_residual_cnn_v5_numpy.py           # Nuisance-orthogonal detector & 6 neural models (pure NumPy)
│   ├── run_high_resolution.py                         # High-resolution 5x291 full-spectrum CNN comparator
│   ├── redraw_figures_4_6.py                          # Plotting script for Figs. 4–6
│   └── redraw_figures_7_9.py                          # Plotting script for Figs. 7–9
└── 04_models_and_outputs/                             # [SAVED TRAINED MODELS, WEIGHTS & PER-EGG PREDICTIONS]
    ├── 01_unmodified_measured_baselines/              # Real ELISA & unmodified measured Raman outputs
    ├── 02_linear_covariance_benchmark_semisynthetic/  # Linear detector weights & paired OOF predictions
    ├── 03_residual_cnn_v5_benchmark_semisynthetic/    # Residual CNN weights, decoys & OOF predictions
    └── 04_high_resolution_cnn_semisynthetic/          # High-resolution CNN fold weights & OOF predictions
```

---

## 3. Quick Verification (One Command, < 3 Seconds)

All Python modeling and verification code uses pure **NumPy** and **pandas** (tested under Python 3.11/3.12 with `numpy >= 2.0`, `pandas >= 2.0`; no GPU or deep-learning framework is required).

From inside `Data submission/`, run:

```bash
python verify_submission_package.py
```

This script independently verifies:
1. Exact **SHA-256 match** of `run_real_only.py`, `run_systematic.py`, `run_physics_residual_cnn_v5_numpy.py`, and their protocol JSON files against the cryptographic hashes logged in the original run manifests (`real_only_manifest.json`, `run_manifest.json`, `cnn_v5_run_manifest.json`).
2. Complete cohort and exclusion accounting (`293` ELISA records → `288` linked eggs, `833` raw Raman scans → `785` unique linked scans, and identical SHA-256 hash on the excluded batch-4 cross-egg duplicate scan pair).
3. Unmodified real-data baselines (`98.9%` D12 estradiol LOBO balanced accuracy; `48.3%`–`56.3%` direct Raman classification).
4. Recomputed balanced accuracies, parameter counts (`483` trainable parameters/seed), concentration recovery (`r = 0.924`, `RMSE = 0.303`, single-draw `r = 0.892`), control responses (`47.9%`–`51.0%`), and high-resolution CNN comparator (`76.6%` nominal, `74.5%` mismatch) directly from the saved `.npz` weight and per-egg OOF prediction archives.

---

## 4. Fixed Splits, Random Seeds, and Full Re-training Notes

- **Fixed 8-Fold Batch Isolation:** All models use the deterministic 8-fold batch-held-out partition in `02_protocols_and_splits/split_manifest.json` (`fold_audit.csv`). All scans of any egg stay in the same fold; all statistics, covariance matrices, repeat-noise pools, decoy selections, thresholds, and neural weights are fitted strictly on the 7 outer training batches.
- **Random Seeds:** Primary benchmark seed `20260916` (specified in `protocol.json` and `cnn_protocol_v5.json`), with 5 deterministic seeds per fold (`SEED + outer_fold * 1000 + seed_index`, `seed_index ∈ {0, 1, 2, 3, 4}`) and 40 Monte Carlo perturbation draws per scenario.
- **Preservation of Original Code Hashes:** The four core Python scripts in `03_code/` are preserved **byte-for-byte identical** to the executed versions recorded in `*_manifest.json`. If re-running end-to-end training from scratch, place the scripts and corresponding `processed/` inputs in the relative layout noted at the top of each script (`Path(__file__).resolve().parent`). All trained weights (`cnn_v5_fold_weights.npz`, `cnn_v5_specificity_filter_weights.npz`, `learned_filter_weights.npz`, `fold_1..8.npz`) and per-egg predictions are already included in `04_models_and_outputs/` for immediate inspection without re-training.

---

## 5. 中文简要说明（供主编审阅参考）

本数据包已按期刊与审稿要求将**实测原始数据**与**半合成基准模型输出**彻底分离，包含：
- `01_measured_raw_data/`：全部 833 条原始拉曼 `.CSV` 光谱、293 条 ELISA 浓度记录、288 枚关联蛋主表、数据清洗排除清单（5 条浓度排除 + 1 对第 4 批 SHA-256 跨蛋重复光谱）、公共波数轴及预处理实测光谱/蛋内重复残差。
- `02_protocols_and_splits/`：全部实验协议 JSON、固定 8 折留一批次划分清单与随机种子。
- `03_code/`：与原始运行清单 SHA-256 完全逐字节一致的预处理、直接基线、线性检测器、残差 CNN（纯 NumPy）及高分辨率全谱 CNN 源码和绘图脚本。
- `04_models_and_outputs/`：已明确拆分为“未改动实测基线（01）”与“半合成基准权重及逐蛋 OOF 预测（02–04）”，涵盖全部训练好的模型权重文件与论文表 1–3、图 4–9 的完整原始结果。
- 根目录下执行 `python verify_submission_package.py` 即可在 3 秒内一键复核全部哈希与论文核心指标。
