# EDA, Ablation & Audit Scripts

Run any script from the repository root with `.venv/bin/python eda/<script>.py`. Figures and summary tables are saved under `outputs/eda/<script_name>/`.

## Phase 1: Initial EDA & Baseline Modeling (`01`–`12`)

| Script | Question | Key Finding | Action |
|---|---|---|---|
| `01_overview.py` | Target balance, schema, IDs | 52.7% positive; `imd_band` (14%) and `highest_education` (1%) hide missingness as `-`/`?`; `submitted_Assessment_1/2` are constant | No resampling; drop `id` and constant columns |
| `02_categorical.py` | Train/test category alignment | `GGG` appears only in test (372 rows, identical layout to `M07`); `A Level` vs `A level` in 44% of test; `imd` `-` (0.60 risk) vs `?` (0.34 risk) | Map `GGG → M07`, normalize case/spacing, preserve distinct `imd` missing tokens |
| `03_imputation_consistency.py` | Hidden constant imputation | `has_score=0` fills scores with medians (`77`/`70`); 14.3% share one median VLE vector (`volume=182`, `days=10`, **95.2% at-risk**); observed window is day 0–28 | Convert placeholders to `NaN` + explicit `no_activity` flag (`volume ≠ sum(weeks)`) |
| `04_duplicates.py` | Exact & behavioral duplicates | 8 exact train duplicates (4 pairs, 0 label conflicts), 3 test rows matching train; 14.4% behavioral duplicates are the `no_activity` block | Keep all rows, group exact pairs in CV, report active-only metrics |
| `05_adversarial.py` | Train/test distribution shift | Adversarial AUC drops from **0.867 → 0.498** after `GGG` + casing fixes (max KS 0.025) | Stratified CV is a faithful proxy |
| `06_preprocess_check.py` | Preprocessing sanity & signal | Fixed `inf` in `active_day_ratio` (day 28); univariate AUC rises (`active_days` 0.65→0.75, `avg_score` 0.62→0.71, cohort pct ranks 0.77) | Validated assertions across all features |
| `07_ablation.py` | Early preprocessing ablation | Raw / +flag / clean / zero-fill / +FE within ±0.001 AUC under early-stopping CV | Keep clean representation for robustness; re-verify under strict nested CV |
| `08_shift_simulation.py` | Impact of test-only corruption | Corrupting validation like test flips 0.68% of raw predictions | Retain label fixes as a safety guarantee |
| `09_model_compare.py` | Model family & threshold impact | LGB / XGB / CatBoost all ~0.8475 AUC; F1@0.50 = 0.763 vs F1@0.40 = 0.776; simulated public F1 std ±0.0096 | Optimize F1 threshold properly; ignore LB deltas < 0.01 |
| `10_error_analysis.py` | Where errors concentrate | `no_activity` / missed-submission rows >0.97 F1; active no-miss subset AUC 0.77; `M07` hardest (~0.70 AUC) | Track hard-segment and `M07` F1 on every ablation |
| `11_tune.py` | Hyperparameter sensitivity | Shallow, regularized trees work best (XGB depth 3, LGB 15 leaves, CatBoost depth 6) | Use conservative regularization |
| `12_enhance.py` | Pruning, extra ranks, stacking | Zero-SHAP pruning, +48 cohort features, and LR stacking all within ±0.0003 AUC | Avoid unnecessary complexity |

## Phase 2: Strict Nested-CV Audit & Ablations (`13`–`27`)

| Script | Purpose |
|---|---|
| `13_question_audit.py` | Verifies the 9 `has_score=0` rows with real submission delays, 4 duplicate pairs, day-28 activity, and weekly engagement motifs |
| `14_nested_experiment.py` | Single-run entrypoint for outer 5-fold `StratifiedGroupKFold` / inner 3-fold threshold CV with fold-local cohort ranks |
| `15_run_plan.py` | Runs the pre-registered candidate matrix sequentially across seeds `42`, `137`, and confirmation seed `20261031` |
| `16_calibration_blend.py` | Evaluates LGB+CatBoost blend and L2-regularized module/cohort partial pooling |
| `17_compare_results.py` | Aggregates nested metrics, paired bootstrap confidence intervals, and per-module / per-motif error breakdowns |
| `18_presentation_stress.py` | Leave-one-presentation-out transfer stress test (`P11`/`P12`/`P21`/`P22`, pooled F1 `0.7600`, AUC `0.8229`) |
| `19_freeze_candidate.py` | Freezes `cat_clean_rank` (seed 42, threshold `0.375`), builds full-train inference and manifest with SHA-256 hashes |
| `20_followup_plan.py` | Equal-budget (500 trees) CatBoost raw vs clean vs rank ablations, hard-segment experts, and MLP screening |
| `21_presentation.py` | Generates presentation diagrams and evaluation plots (`outputs/eda/21_presentation/`) |
| `22_artifact_audit.py` | Independently recomputes nested metrics, checks group/fold integrity, and verifies notebook vs submission byte parity |
| `23_route_rank.py` | Evaluates routing `M07` to a non-rank CatBoost (+0.00018 mean gain; rejected) |
| `25_historical_audit.py` | Audits legacy artifacts prior to the nested-CV protocol |
| `26_submission_gate.py` | Pre-submission verification gate (format, ID alignment, SHA-256, and submission ledger) |
| `27_archive.py` | Indexes experiment artifacts and hashes for reproducibility |
