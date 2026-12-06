# Predicting Student Performance with Behavioral Features in Knowledge Tracing — code package

Code, tests, and aggregate results for the written report. The raw data and all student-level files are **not** included.

## 1. Data (not included)

Dataset: ASSISTments 2009–2010 Skill Builder (corrected version), to be downloaded from
https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010.
The data terms do not allow redistributing the data, so please download it yourself.

Expected layout (all under `data/`, which is git-ignored):

```
data/skill_builder_data.xlsx                      # original version
data/skill_builder_data_corrected_collapsed.xlsx  # corrected version (used in the report)
```

Intermediate files are created in `data/raw/` and `data/interim/` by the steps below.

## 2. Environment

Python 3.14.4 with the packages in `requirements.txt` (pandas 3.0.6, numpy 2.5.4, scikit-learn 1.9.1, scipy 1.18.1, matplotlib 3.11.2 were used).
Please keep pandas, numpy, and scikit-learn at these versions: the inner 5-fold split used for `item_diff` depends on the scikit-learn version.

```
pip install -r requirements.txt
```

## 3. Layout

```
src/data_prep/      xlsx -> csv, skill subset, student-level split, EDA (summaries only)
src/featurize/      causal feature pipeline (R0, R0d/R1, R1r)
src/common/         cross-validation, evaluation A/B/C, cluster bootstrap, final-test metrics
src/experiments/    lr/, rf/, variant_r1r/, cross_school/, m_sensitivity/, final_test/
src/analysis/       error analysis (out-of-fold predictions; the test set is not used)
src/report/         report tables and figures
tests/              20 test scripts, one per module
results/            aggregate result tables and logs (see results/INDEX.md)
figures/            report figures and their aggregate source data
```

Scripts add `src/` to `sys.path` and then import `src/_setup_path.py`, which puts every subfolder of `src/` on the import path; module file names are therefore unique. Run everything from the repository root.

## 4. Reproduction order

Run every command from the repository root with `python3`. Scripts print summaries to stdout; the redirects below store them as in the stored logs. Commands and outputs follow the script docstrings and `results/INDEX.md`.

**Rerun check (2026-12-06).** Steps 3–15 were rerun in a separate copy of this package (with `data/` copied in); steps 1 and 2 were skipped (the existing `data/raw` and `data/interim` were used), step 3 was run with `--force`, and steps 16 and 17 were not rerun. The regenerated `split_users.csv` is byte-identical to the original (sha256). The regenerated result files were compared with the stored ones (csv: text cells identical and numeric cells within 1e-9; txt and logs: all number tokens, timing lines skipped): all ROC-AUC / PR-AUC values and all paired results agree cell by cell. The only numeric differences are four cells of `results/02_analysis/rf_cv.csv` (and the matching numbers in `results/03_process/rf_run.log`): F1 and Accuracy (mean and standard deviation) of the RF of R0 (`max_depth=8`, `min_samples_leaf=50`) in evaluation A, which differ from the stored values by up to 3.3e-4 (in the 4th decimal). Two further reruns of step 8 differed from the stored file and from each other in exactly these four cells, so the difference is run-to-run variation, not a change of code. The likely cause (an assumption): F1 and Accuracy use the threshold chosen from the training-row predictions, and the multithreaded random forest (`n_jobs=-1`) gives predicted probabilities that differ by about 1e-16 between runs; in a check with two identical R0 RF runs the predictions differed by at most 4.4e-16 and the chosen threshold differed in one fold. The stored files keep the original values. A few text lines of three stored logs and EDA files were adjusted to the exact wording printed by the scripts (numbers unchanged).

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
| 9 | `python3 src/experiments/variant_r1r/run_r1r.py > results/03_process/r1r_run.log 2>&1`, then `python3 src/experiments/variant_r1r/finalize_r1r_results.py` | `r1r_*.csv` (the second script reorganizes the raw output of the first and refuses to run twice) |
| 10 | `python3 src/experiments/cross_school/make_xschool_groups.py` | `data/split_groups.csv`, `results/01_preprocessing/xschool_{groups,folds}.csv` |
| 11 | `python3 src/experiments/cross_school/run_xschool.py > results/03_process/xschool_run.log 2>&1` | `xschool_*.csv`, `xschool_unseen_problems.csv` |
| 12 | `python3 src/experiments/cross_school/run_xschool_r0.py > results/03_process/xschool_r0_run.log 2>&1` | `xschool_r0_*.csv` |
| 13 | `python3 src/analysis/run_error_analysis.py > results/03_process/error_analysis_run.log 2>&1`, then `python3 src/analysis/run_error_hint_excl_t1.py > results/03_process/error_hint_excl_t1_run.log 2>&1` | `error_*.csv` |
| 14 | `python3 src/experiments/m_sensitivity/run_m_sensitivity.py > results/03_process/m_sensitivity_run.log 2>&1` | `m_sensitivity_{cv,verdict}.csv` |
| 15 | `python3 src/report/check_smoothing_m.py`, `python3 src/report/report_features_r1.py` | `results/01_preprocessing/smoothing_m_estimate.txt`, `r1_feature_stats.csv` |
| 16 | `python3 src/experiments/final_test/run_final_test.py --run-real-test > results/03_process/test_final_run.log 2>&1` | `test_final_{a,paired,b_c,threshold}.csv` |
| 17 | `python3 src/report/make_report_tables.py`, `python3 src/report/make_figures.py` | `results/05_report_tables/`, `figures/` |

Output files without a folder are in `results/02_analysis/`. Step order matters where a script reads an earlier output (for example steps 7, 8, 9 and 12 read `r1_lr_*.csv`, and step 12 reads `xschool_a_folds.csv` from step 11). `features.py` has a `__main__` entry point (read in the source), so it can be run directly as a script.

Measured run times of the rerun (one machine, wall clock): step 3b (the four EDA scripts) 1–3 s each; step 4 1 s; step 5 14 s; step 6 90 s; step 7: `make_lr_fold_scores.py` 7 s and `run_ablation_lr.py` 646 s; step 8 446 s (two further reruns: 382 s and 584 s); step 9: `run_r1r.py` 758 s and `finalize_r1r_results.py` under 1 s; step 10 2 s; step 11 110 s; step 12 23 s; step 13: `run_error_analysis.py` 426 s and `run_error_hint_excl_t1.py` 734 s; step 14 107 s; step 15: `check_smoothing_m.py` 2 s and `report_features_r1.py` 2 s. Not timed: steps 1, 2 and 3; step 16 (run once for the report, its time was not recorded); step 17 (not rerun).

### Final test (step 16)

The test set was evaluated **once**, with the code frozen at tag `freeze-before-test` (commit 629045b). The script refuses to run if the working tree is not clean or if its output files already exist. The resulting `test_final_*.csv` files are included here; to rerun, remove them first.
Running the script without `--run-real-test` only performs a self-check on synthetic data (it reads no data and writes no files).

## 5. Tests

Each test is a plain script (no pytest): `python3 tests/<path>/<test_file>.py`. Of the 20 tests, 6 run without `data/` (checked by running them in an extracted copy of this package): `tests/common/test_eval_final.py`, `tests/common/test_evaluate_metric.py`, `tests/experiments/final_test/test_final_test.py`, `tests/experiments/lr/test_lr_fold_scores.py`, `tests/experiments/variant_r1r/test_r1r_verdict.py`, `tests/report/test_report_tables.py`. 13 need files under `data/interim/` (`features_r0.csv`, `main_s47_311.csv`, `split_users.csv` and `data/split_groups.csv` come from the steps of Section 4): `tests/analysis/test_error_analysis.py`, `tests/common/test_r0_cv.py`, `tests/common/test_r1_cv.py`, `tests/experiments/cross_school/test_xschool.py`, `tests/experiments/cross_school/test_xschool_r0.py`, `tests/experiments/lr/test_ablation.py`, `tests/experiments/m_sensitivity/test_m_sensitivity.py`, `tests/experiments/rf/test_rf_cv.py`, `tests/featurize/test_features.py`, `tests/featurize/test_features_r1.py`, `tests/featurize/test_features_r1r.py`, `tests/report/test_check_smoothing_m.py`, `tests/report/test_report_features_r1.py`. `tests/report/test_figures.py` must be run inside a git repository because it calls `git ls-files`; in a directory that is not a git repository it fails, and this is not a missing-data failure (it does not need `data/`). With the data present and inside the repository, all 20 passed when this package was prepared.

## 6. Results map

`results/INDEX.md` lists every result file, the script that produces it, and its status. Text cells of the result tables are in English.

| Report item | Files |
|---|---|
| Validation main results, evaluation A (and C) | `results/05_report_tables/a_main_A.csv` (A), `a_main_C.csv` (C); sources `results/02_analysis/r1_lr_cv.csv`, `rf_cv.csv` |
| Test main results (ROC-AUC / PR-AUC with intervals, next to the 5-fold values) | `results/02_analysis/test_final_a.csv` |
| Test paired delta-AUC (primary R1 − R0d; secondary R0d − R0) | `results/02_analysis/test_final_paired.csv` |
| Test position buckets (B) and fixed cut points (C), thresholds / F1 / Accuracy | `results/02_analysis/test_final_b_c.csv`, `test_final_threshold.csv` |
| Validation ablation | `results/05_report_tables/c_ablation.csv` (sources `ablation_lr_cv.csv`, `ablation_lr_paired.csv`; steps in `ablation_lr_steps.csv`) |
| R1r variant (post hoc) | `results/02_analysis/r1r_*.csv` |
| School-group split (cross-school) | `results/05_report_tables/e_cross_school.csv` (sources `xschool_*.csv`) |
| Error analysis | `results/05_report_tables/h_error_segments_{LR,RF}.csv`, `i_error_confusion.csv`, `j_calibration_{LR,RF}.csv`, `j_calibration_ece.csv`, `k_high_confidence.csv`; figure `figures/fig5_error_analysis.*` |

Mapping to the report: Table 3 -> `results/05_report_tables/a_main_A.csv`; Table 4 -> `results/02_analysis/test_final_a.csv`; Table 5 -> `results/02_analysis/test_final_paired.csv`; Figure 1 -> `figures/fig5_error_analysis.*` (the error-analysis figure).

## 7. Protocol

Condensed rules; where a date is given it is the date of the git commit that recorded the rule (`YYYY-MM-DD`).

**General honesty rules**
- Split (2026-11-03): by student, 15% of the students are held out as the test set (262 students) and the rest get a 5-fold GroupKFold; the seed is 42 and was never changed to improve a score; the split is stored once and never regenerated.
- The test students are not used for modeling, tuning, feature statistics, error analysis or figures; the only use is the single final evaluation (2026-11-24). Test results are not used to change any setting and are reported as they are, including when they are worse than validation.
- Features and models are selected only by the 5-fold ROC-AUC on all rows (evaluation A), and all training-set statistics (percentiles, medians, fill values, item difficulty) are recomputed inside each fold from the training rows only.
- Number of tried variants is disclosed: 2 R1 feature versions (R1 and R1r); 9 RF settings per feature set (so the best RF setting of A is slightly optimistic); 1 m-sensitivity experiment. R1r is a post-hoc variant designed after the R1 results were seen and must be shown next to R1; its criterion is documented in `src/experiments/variant_r1r/run_r1r.py` and was committed on 2026-11-09 together with its results, so its registration time cannot be verified from the git history.
- Only aggregate numbers are stored; no `user_id`, school, class or teacher identifiers and no per-row predictions are in the repository.

**Cross-school experiments (registered 2026-11-10)**
- Schools sharing a class or teacher are merged into groups (union-find) on trainval; stop if the largest group exceeds 40% of the trainval rows or there are fewer than 5 groups; 5-fold GroupKFold over the groups (no shuffle).
- R0d and R1 with the same models (LR, and RF with the fixed settings) and the same evaluation; the cluster bootstrap of C resamples groups; R1 − R0d is compared per fold.
- Supplementary R0 → R0d check (LR only): mean delta-AUC >= +0.06 reads as "transfers", < +0.04 as "a considerable part is a school / class effect", in between no conclusion.

**Error analysis (registered 2026-11-10)**
- Uses only the 5-fold validation predictions (LR and RF x R0d and R1), regenerated in memory and checked against the stored result (difference < 1e-9); nothing row-level is stored.
- Segments: position, skill, item_diff tertiles, hint history; per segment ROC-AUC, PR-AUC and the paired delta-AUC of R1 − R0d with a student-level cluster bootstrap (2000 resamples, seed 42).
- Confusion matrix at the F1-maximizing threshold of each fold's training rows (wrong answer = positive class), calibration with 10 equal-width bins and ECE, and two high-confidence error groups (predicted correct >= 0.8 but wrong; predicted <= 0.2 but correct).
- The exclusion of t = 1 rows in the hint-history segment is a descriptive supplement added afterwards and does not overwrite the registered result.

**Sensitivity of item_diff to its smoothing parameter m (registered 2026-11-23)**
- Only reported; the adopted values (47 -> 5, 311 -> 20) are kept whatever the result. One skill is changed at a time: 47 in {4, 5, 6}, 311 in {16, 20, 24}; R0d and R1, LR and RF.
- Criterion fixed in advance: a (model, feature set) is "insensitive" if every setting changes A ROC-AUC by less than 0.002 relative to the adopted values and R1 − R0d is better in 5/5 folds in every setting; the overall verdict is insensitive only if all four are.

**Final test evaluation (registered 2026-11-24; clarified the same day before any test result existed)**
- Models: R0, R0d, R1, each with LR and RF (6 models), trained on all of trainval (1,481 students) with the hyperparameters chosen by the 5-fold CV (no new search); all statistics are recomputed on all of trainval; thresholds for F1 / Accuracy come from the training-row predictions.
- Reported: ROC-AUC and PR-AUC on all test rows with a student-level cluster bootstrap 95% interval (2000 resamples, seed 42); the position buckets B; C at t = 6 and t = 11 with intervals; F1, Accuracy and the confusion matrix (descriptive); the 5-fold mean ± standard deviation next to the test values.
- Paired delta-AUC on all rows only, four in total: R1 − R0d (primary, pre-registered) and R0d − R0 (secondary, descriptive, no multiplicity correction), for LR and RF; no paired differences are computed for C.
- Reading rule: an interval containing 0 is "cannot confirm" (no conclusion); lower bound > 0 is "improved"; upper bound < 0 is "worse".
- The outputs are aggregates only and the script can be run only once: it aborts if the working tree is not clean or an output file already exists.

## 8. Notes

- No student-level data is included: result files are aggregates, and tests generate synthetic data or read files under `data/`.
- Ordering within a student uses `order_id`, which the data describe as non-chronological (see the report, Section 2).
- Text labels that the scripts write into result files or compare against (verdicts such as the reading of the criteria and of the final-test intervals, row and item labels, feature descriptions) were translated to English; the string constants in the scripts and the matching literals in the tests were changed to the same English wording, and the stored result files carry the same wording. The numbers in the stored files were compared cell by cell with the original ones and are unchanged. The rerun check of Section 4 (steps 3–15 in a separate copy) reproduced all stored files except four F1 / Accuracy cells of `rf_cv.csv` (up to 3.3e-4, run-to-run variation, see Section 4); step 16 (final test) was not rerun.
