# Measured Real Data Dictionary (`01_measured_raw_data/`)

> **Important provenance notice:** Every file in `01_measured_raw_data/` contains **measured laboratory data only**. No artificial spectral targets, synthetic perturbations, or model predictions appear anywhere in this directory.

## File Inventory

| File / Folder | Content & Provenance |
| :--- | :--- |
| `raw_raman_scans/ycy1/` … `ycy8/` | All **833** acquired raw confocal Raman spectra (`.CSV`, two columns: Raman shift in $\mathrm{cm}^{-1}$ from ~99 to ~3501 $\mathrm{cm}^{-1}$ and raw intensity). Of these, **785** unique scans link to the 288 modeling eggs, **2** scans in batch 4 (`ycy4/15.3.CSV` and `ycy4/16.1.CSV`) are exact SHA-256 binary duplicates discarded prior to averaging, and **46** scans belong to eggs without valid paired endocrine records. |
| `estradiol_elisa_all_293_with_batches.csv` | All **293** complete D12 allantoic-fluid estradiol ELISA records (`147` females, `146` males) across the 8 batches. Columns: `sample_id`, `concentration` (pg/mL), `sex` (`0` = Female, `1` = Male), `batch` (`1`–`8`), `sex_label`, `record_key`. |
| `master_egg_table_288_linked.csv` | The exact **288** Raman-linked modeling cohort (`144` females, `144` males, `785` unique scans). Columns: `egg_key` (`B1_E01`…`B8_E37`), `batch`, `sample_id`, `concentration` (pg/mL), `sex` (`0` = Female, `1` = Male), `repeat_count`, `source_excel_row`, `spectrum_files`, `repeat_shape_correlation`, `sex_label` (`母` = Female, `公` = Male; preserved byte-identical to original pipeline input for SHA-256 verification). |
| `spectrum_file_index_833.csv` | Complete index of all 833 acquired Raman CSV files mapping `batch`, `sample_id`, `repeat_id`, `relative_path`, `valid_spectrum`, and `cross_egg_duplicate`. |
| `data_cleaning_exclusion_log.csv` | Explicit English audit log detailing all **5** excluded ELISA records (4 conflicting duplicate-ID entries in batches 3 and 4; 1 egg in batch 5 lacking Raman scans) and **1** cross-egg duplicate Raman scan pair (2 files in batch 4 with identical SHA-256 hash). |
| `batch_qc_summary.csv` | Batch-level cohort summary (basis for Table 1 in the manuscript). |
| `wavenumber_axis_400_1800.csv` | Common interpolated Raman wavenumber grid (`400.8614` to `1799.964` $\mathrm{cm}^{-1}$, `1,452` points, native median spacing `0.964` $\mathrm{cm}^{-1}$). |
| `preprocessed_measured_spectra.npz` | Preprocessed unmodified measured spectra on the common grid (`axis`: `(1452,)`, `single_scan`: `(288, 1452)`, `mean_fusion`: `(288, 1452)`, `median_fusion`: `(288, 1452)`, `correlation_weighted_fusion`: `(288, 1452)`, `physics_features`: `(288, 49)`). |
| `measured_repeat_residuals.npz` | Within-egg repeat-scan residuals computed strictly from the **251** multi-scan eggs (`residuals`: `(748, 1452)`, `egg_index`: `(748,)`). Batch-5 single-scan eggs (`37` eggs) are excluded from the residual pool. |
| `source_data_audit_and_manifests/` | Original data-ingestion audit summaries and SHA-256 manifests (`source_manifest.json`, `real_baseline_analysis_summary.json`, `raw_spectra_audit.json`). |
