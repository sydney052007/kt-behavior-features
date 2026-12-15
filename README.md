# Predicting Student Performance with Behavioral Features in Knowledge Tracing — code package

Code, tests, and aggregate results for the report. The raw data and all student-level files are not included.

## 1. Data

ASSISTments 2009–2010 Skill Builder data (original and corrected versions), obtained from the official ASSISTments data page:
<https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010>

**This package does not include the raw data or any student-level file.** The data terms do not allow redistribution, so please download it yourself from the page above and place the two files under `data/`:

```
data/skill_builder_data.xlsx
data/skill_builder_data_corrected_collapsed.xlsx
```

**Acknowledgement.** The data come from the ASSISTments project (Worcester Polytechnic Institute); we thank the ASSISTments team for making them available. As the data page requests, we cite the ASSISTments system paper: Feng, M., Heffernan, N. T., & Koedinger, K. R. (2009). Addressing the assessment challenge in an Intelligent Tutoring System that tutors as it assesses. *User Modeling and User-Adapted Interaction, 19*, 243–266.

## 2. Environment

Python 3.14.4, pandas 3.0.6, numpy 2.5.4, scikit-learn 1.9.1, scipy 1.18.1, matplotlib 3.11.2.

```
pip install -r requirements.txt
```

Keep pandas, numpy and scikit-learn at these versions: the inner 5-fold grouping used for `item_diff` depends on the scikit-learn version.

## 3. Layout

```
src/data_prep/     data conversion, subset, split, EDA
src/featurize/     causal features (R0, R0d/R1, R1r)
src/common/        cross-validation, evaluation, bootstrap
src/experiments/   LR, RF, R1r, cross-school, m sensitivity, final test
src/analysis/      error analysis
src/report/        report tables and figures
tests/             test scripts
results/           aggregate results and logs (see results/INDEX.md)
figures/           report figures and their source data
```

## 4. Reproduction

| # | Command | Output |
|---|---|---|
| 1 | `python3 src/data_prep/xlsx_to_csv.py data/skill_builder_data.xlsx data/raw/original.csv --no-header`, then `python3 src/data_prep/xlsx_to_csv.py data/skill_builder_data_corrected_collapsed.xlsx data/raw/corrected_collapsed.csv` | `data/raw/original.csv`, `data/raw/corrected_collapsed.csv` |
| 2 | `python3 src/data_prep/make_subset.py > results/01_preprocessing/make_subset_summary.txt` | `data/interim/{corrected,original,main}_s47_311.csv` |
| 3 | `python3 src/data_prep/make_split.py > results/01_preprocessing/split_summary.txt` | `data/interim/split_users.csv` (refuses to overwrite an existing split unless `--force`) |
| 3b | `python3 src/data_prep/eda/eda_w1_a.py > results/01_preprocessing/eda_w1/eda_w1_a.txt` (likewise `b`, `c`, `d`) | `results/01_preprocessing/eda_w1/*.txt` (optional) |
| 4 | `python3 src/featurize/features.py` | `data/interim/features_r0.csv` |
| 5 | `python3 src/experiments/lr/run_r0_lr.py` | `data/interim/oof_r0_lr.csv`, `results/02_analysis/r0_lr_cv.csv` |
| 6 | `python3 src/experiments/lr/run_r1_lr.py` | `r1_lr_{cv,paired,coef}.csv`, `data/interim/oof_cmp_{R0,R0d,R1}.csv` |
| 7 | `python3 src/experiments/lr/make_lr_fold_scores.py`, `python3 src/experiments/lr/run_ablation_lr.py` | `r1_lr_folds.csv`, `ablation_lr_*.csv` |
| 8 | `python3 src/experiments/rf/run_rf.py > results/03_process/rf_run.log 2>&1` | `rf_*.csv` |
| 9 | `python3 src/experiments/variant_r1r/run_r1r.py > results/03_process/r1r_run.log 2>&1`, then `python3 src/experiments/variant_r1r/finalize_r1r_results.py` | `r1r_*.csv` |
| 10 | `python3 src/experiments/cross_school/make_xschool_groups.py` | `data/split_groups.csv`, `results/01_preprocessing/xschool_{groups,folds}.csv` |
| 11 | `python3 src/experiments/cross_school/run_xschool.py > results/03_process/xschool_run.log 2>&1` | `xschool_*.csv`, `xschool_unseen_problems.csv` |
| 12 | `python3 src/experiments/cross_school/run_xschool_r0.py > results/03_process/xschool_r0_run.log 2>&1` | `xschool_r0_*.csv` |
| 13 | `python3 src/analysis/run_error_analysis.py > results/03_process/error_analysis_run.log 2>&1`, then `python3 src/analysis/run_error_hint_excl_t1.py > results/03_process/error_hint_excl_t1_run.log 2>&1` | `error_*.csv` |
| 14 | `python3 src/experiments/m_sensitivity/run_m_sensitivity.py > results/03_process/m_sensitivity_run.log 2>&1` | `m_sensitivity_{cv,verdict}.csv` |
| 15 | `python3 src/report/check_smoothing_m.py`, `python3 src/report/report_features_r1.py` | `results/01_preprocessing/smoothing_m_estimate.txt`, `r1_feature_stats.csv` |
| 16 | `python3 src/experiments/final_test/run_final_test.py --run-real-test > results/03_process/test_final_run.log 2>&1` | `test_final_{a,paired,b_c,threshold}.csv` |
| 17 | `python3 src/report/make_report_tables.py`, `python3 src/report/make_figures.py` | `results/05_report_tables/`, `figures/` |

Output files without a folder are in `results/02_analysis/`.

- Run from the repository root; steps 7, 8, 9, 11, 13 and 14 take about 2–19 minutes each (step 13: both scripts together).
- Final test (step 16): evaluated once with the code frozen at tag `freeze-before-test` (629045b); the script refuses to run if the output files exist, and `test_final_*.csv` are included.
- Steps 3–15 were rerun in a separate copy and match the stored results, except F1/Accuracy of the R0 Random Forest (up to 3e-4, run-to-run variation from threshold selection); ROC-AUC and PR-AUC are identical. Steps 1, 2, 16 and 17 were not rerun.
- The code in this package differs from the frozen version (629045b) only in comments, docstrings, and the English wording of printed or stored text; the syntax trees are otherwise identical (checked by comparison).

## 5. Tests

Each test is a standalone script: `python3 tests/<path>/<file>.py`. Of the 20 tests, 13 need `data/` and 7 do not; `tests/report/test_figures.py` (one of the 7) must be run inside a git repository.

## 6. Results

`results/INDEX.md` lists the result files by folder, with the script that produces each group and a short description.

| Report item | Files |
|---|---|
| Table 3 (validation, evaluation A) | `results/05_report_tables/a_main_A.csv` |
| Table 4 (test results) | `results/02_analysis/test_final_a.csv` |
| Table 5 (test paired differences) | `results/02_analysis/test_final_paired.csv` |
| Figure 1 (error analysis) | `figures/fig5_error_analysis.*` |
| Validation ablation | `results/05_report_tables/c_ablation.csv` |
| R1r variant (post hoc) | `results/02_analysis/r1r_*.csv` |
| School-group split | `results/05_report_tables/e_cross_school.csv` |
| Error analysis tables | `results/05_report_tables/{h_error_segments_*,i_error_confusion,j_calibration_*,k_high_confidence}.csv` |
