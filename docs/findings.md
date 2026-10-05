# DSCO 2026 — EDA & Preprocessing Findings

Run any script with `.venv/bin/python eda/<script>.py`; figures go to `outputs/eda/<script>/`.

| Script | Question | Finding | Action |
|---|---|---|---|
| `01_overview` | Target, schema, id | 52.7% positive (balanced). `imd_band` 14% and `highest_education` 1% hide missing values as `-`/`?`. `submitted_Assessment_1/2` are constant. Ids are sorted by module. | No resampling. Drop `id` and the constant columns. |
| `02_categorical` | Train/test categories | `GGG` appears only in test (372 rows): same presentation lengths/layout as M07, classifier predicts 91% M07, interleaved row-by-row with M07 in the test id stream → **GGG = M07** (67% of test M07 renamed). `A Level` (train) vs `A level` (test, 44% of rows). One M05 row (id 24112) is really M07. `imd '-'` risk 0.60 vs `'?'` 0.34 → different tokens. | Map GGG→M07, normalise case, keep the two imd tokens separate, ordinal encodings. |
| `03_imputation_consistency` | Hidden imputation | has_score=0 → every score column = median (77 / 70 / -1 / 4.25). Per-assessment fill when not completed. **14.3% of rows share one median activity vector** (volume=182, days=10…): no VLE record, **95.2% at-risk** vs 45.6%. All other rows satisfy every documented formula. The day window is 0..28, not 0..27. | Placeholders → NaN + `no_activity` flag (detected from `volume != sum(weeks)`). |
| `04_duplicates` | Leakage / memorisation | 8 exact duplicate rows, 0 label conflicts, 3 test rows equal to a train row. 14.4% "behavioural duplicates" = the imputed no-activity block; same share in test (14.6%). No student id → no group split possible or needed. | Keep the rows (it's a real population), flag them, also report metrics on the active-only subset. |
| `05_adversarial` | Train/test shift | Adversarial AUC **0.867 raw → 0.498** after the GGG + `A level` fixes. Max KS 0.025. | Stratified K-fold CV is a faithful LB proxy. |
| `06_preprocess_check` | Is the prepo correct? | Caught `inf` in `active_day_ratio` (first day = 28) → fixed the denominator. All assertions pass. Univariate AUC: active_days 0.65→0.75, avg_score 0.62→0.71; cohort pct ranks are the best single features (0.77). | Fixed. |
| `07_ablation` | Does the prepo help the model? | raw / +flag / clean / clean→0 / +FE all within **±0.001 AUC** (0.846–0.847). GBDTs already isolate the exact placeholder values. | Keep the clean pipeline for robustness; don't expect gains from it. |
| `08_shift_simulation` | Does the test-only corruption hurt? | Corrupting validation like test flips only 0.68% of raw-model predictions; AUC unchanged. | The fix is a safety fix, not a score gain. |
| `09_model_compare` | Which model? | LGB 0.8473 / XGB 0.8476 / Cat 0.8475 / LogReg 0.8409 AUC; blend 0.8482. F1@0.5 = 0.763 vs **F1@0.40 = 0.776** — the threshold matters more than the model. Simulated public F1 std ±0.0096, median |pub−priv| gap 0.008. | Equal blend + OOF threshold. Ignore LB moves < 0.02. |
| `10_error_analysis` | Where are the errors? | No-activity / missed-submission rows: F1 > 0.97. Active, nothing missed: AUC 0.77 (the hard core). M07 is the worst module (AUC ~0.70, no graded work by week 4). | Global threshold (per-cohort thresholds would overfit). |
| `11_tune` | Hyperparameters | Optuna on OOF AUC: LGB 0.8473→0.8476, XGB 0.8476→0.8477, Cat 0.8475→0.8477. Best trees are shallow (XGB depth 3, LGB 15 leaves) = low-order signal. | Tuned params injected into the notebook (more regularised = safer on private). |
| `12_enhance` | Last ideas | Prune 13 zero-SHAP feats 0.8474, +48 cohort pct/z feats 0.8476, LR stacking 0.8483 = mean blend 0.8482. All within ±0.0003. | **Ceiling reached: AUC ≈ 0.848, F1 ≈ 0.776.** Keep the simple equal blend. |

Notebook: `notebooks/build_dsco.py` → `notebooks/dsco_at_risk.ipynb` (Kaggle GPU T4 x2).
