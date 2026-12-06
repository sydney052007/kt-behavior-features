# results/

Aggregate result tables and logs only: no student-level data.

## 01_preprocessing

| Files | Script | Content |
|---|---|---|
| `eda_w1/*.txt` | `src/data_prep/eda/eda_w1_[a-d].py` | Exploratory data analysis summaries |
| `make_subset_summary.txt` | `src/data_prep/make_subset.py` | Skill 47 / 311 subset sizes |
| `split_summary.txt` | `src/data_prep/make_split.py` | Train / test and fold split summary |
| `r1_feature_stats.csv` | `src/report/report_features_r1.py` | Descriptive statistics of the 13 features |
| `smoothing_m_estimate.txt` | `src/report/check_smoothing_m.py` | Re-estimate of item_diff smoothing parameter m |
| `xschool_groups.csv`, `xschool_folds.csv` | `src/experiments/cross_school/make_xschool_groups.py` | School-group split summary |
| `xschool_unseen_problems.csv` | `src/experiments/cross_school/run_xschool.py` | Share of unseen problems in validation rows |
| `r1r_feature_stats.csv` | `src/experiments/variant_r1r/` | R1r new-feature statistics (post hoc variant) |

## 02_analysis

| Files | Script | Content |
|---|---|---|
| `r0_lr_cv.csv` | `src/experiments/lr/run_r0_lr.py` | R0 logistic regression, 5-fold results |
| `r1_lr_*.csv` | `src/experiments/lr/run_r1_lr.py`, `make_lr_fold_scores.py` | LR for R0, R0d, R1: results, paired, coefficients |
| `ablation_lr_*.csv` | `src/experiments/lr/run_ablation_lr.py` | LR feature ablation |
| `rf_*.csv` | `src/experiments/rf/run_rf.py` | Random forest grid, results, paired differences |
| `r1r_*.csv`, `r1_minus_r0d_pr_auc.csv` | `src/experiments/variant_r1r/` | R1r results (post hoc variant) |
| `xschool_*.csv` | `src/experiments/cross_school/run_xschool.py`, `run_xschool_r0.py` | School-group split results |
| `error_*.csv` | `src/analysis/run_error_analysis.py`, `run_error_hint_excl_t1.py` | Error analysis tables |
| `m_sensitivity_*.csv` | `src/experiments/m_sensitivity/run_m_sensitivity.py` | Sensitivity to smoothing parameter m |
| `test_final_*.csv` | `src/experiments/final_test/run_final_test.py` | Test results (single final evaluation run) |

## 03_process

| Files | Script | Content |
|---|---|---|
| `*.log`, `r1r_rf_grid.csv` | the scripts above | Run logs of the scripts |

## 05_report_tables

| Files | Script | Content |
|---|---|---|
| `*.csv` | `src/report/make_report_tables.py` | Wide report tables built from 02_analysis |
