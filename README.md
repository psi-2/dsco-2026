# DSCO 2026: Early At-Risk Student Detection

**Finalist, [Data Science Club Olympiads (DSCO) 2026](https://www.kaggle.com/competitions/data-science-club-olympiads-competition)** (Data Science Club, Binus University).

Early prediction of academic risk (`at_risk = 1`) from the first four weeks of demographics, assessments, and virtual learning environment (VLE) interactions. The pipeline pairs leak-free data recovery, within-cohort percentile ranking, and nested threshold optimization for binary F1.

| Leaderboard | F1 Score | Notes |
|---|---|---|
| Public | 0.78443 | Audited train-only CatBoost (`cat_clean_rank`) |
| Private | **0.79363** | Final private leaderboard (Top-10 Finalist) |

- Final notebook (train-only CatBoost): [`notebooks/final_train_only.ipynb`](notebooks/final_train_only.ipynb) (nested 5×3 CV F1 `0.7738 ± 0.0005`, public `0.78443`)
- Final notebook (LightGBM + DAE-MLP blend): [`notebooks/dsco_lgbm_dae_pair_final.ipynb`](notebooks/dsco_lgbm_dae_pair_final.ipynb) (5-fold OOF F1 `0.77427`, AUC `0.84778`)
- Presentation & analysis notes: [`docs/presentation.md`](docs/presentation.md), [`docs/findings.md`](docs/findings.md)

## Problem

The competition asks to classify 26,086 training and 6,502 test student-course registrations (62 features, 52.7% positive) using only Weeks 1–4 activity. Exploratory analysis revealed hidden constant imputation, test-only label corruption, and sharp threshold sensitivity:

| Finding | Train (26,086) | Test (6,502) |
|---|---|---|
| Placeholder no-activity VLE block (`volume ≠ sum(weeks)`) | 14.3% (95.2% at-risk) | 14.6% |
| Masked assessment scores (`has_score = 0`) | 38.5% (9 rows keep real delays) | 38.5% |
| Un-anonymized `GGG` module label (really `M07`) | 0% | 372 rows (67% of `M07`) |
| Education casing mismatch (`A Level` vs `A level`) | 0% | 44% |
| Exact duplicate feature rows | 8 rows (4 pure pairs) | 3 rows matching train |
| Adversarial AUC (raw → cleaned) | — | **0.867 → 0.498** |

No-activity and missed-submission segments already achieve F1 > 0.97. Leaderboard F1 is decided on active students with no missed submissions (~61% of rows) and modules with zero assessments due by Week 4 (`M05`/`M07`, AUC ~0.70–0.72).

## Approach

```
raw weeks 1-4 table ─→ label & placeholder recovery (GGG→M07, NaN + no_activity, preserve real delays)
                    ─→ within-cohort percentile ranks (7 activity/score signals per module × presentation)
                    ─┬─ CatBoost (500 trees, depth 6, lr 0.05, L2 3) ─→ inner-CV global F1 threshold (0.375)
                     └─ LightGBM (198 feats) + Swap-Noise DAE-MLP    ─→ 50/50 logit blend + plug-in E[F1]
```

1. **Label hygiene & placeholder recovery.** Test rows labeled `GGG` share `M07` presentation lengths and feature signatures; mapping `GGG → M07` and normalizing education/region strings drops adversarial AUC from `0.867` to `0.498`. Median-imputed VLE rows (`interaction_volume ≠ sum(week1..4)`) are converted to `NaN` plus an explicit `no_activity` flag, while `has_score = 0` masks constant score fills (`77`/`70`) without wiping real submission delays.
2. **Within-cohort percentile ranks.** Activity scale varies widely across `code_module × code_presentation` cohorts (median clicks range from 37 to 432). Empirical CDF percentile ranks fit strictly inside each training fold lift univariate AUC from `0.65 → 0.75` (`active_days`) and `0.62 → 0.71` (`avg_score`), reaching `0.77` on top cohort-rank features.
3. **Leak-free nested validation.** Exact feature duplicates are grouped with `StratifiedGroupKFold` (outer 5-fold stratified by `cohort × target`). Global F1 thresholds are selected inside inner 3-fold CV with 5-point smoothing so outer validation never sees threshold tuning or early stopping. Moving the threshold from `0.50` to `0.375` adds `+0.011` to `+0.016` F1—more than any model family swap.
4. **Controlled ablations & model diversity.** Fixed 500-tree ablations across seeds `42`, `137`, and confirmation seed `20261031` test every feature and modeling hypothesis (cleaning, cohort ranks, 4-week motifs, partial pooling, hard-segment experts, `M07` routing, MLP). A companion notebook pairs LightGBM with a Swap-Noise Denoising Autoencoder (DAE) + MLP via a 50/50 logit blend and plug-in expected-F1 thresholding.

## Results

| Pipeline | Validation F1 | AUC | Hard-Segment F1 | M07 F1 | Notes |
|---|---:|---:|---:|---:|---|
| CatBoost raw baseline (345 trees) | 0.7719 ± 0.0010 | 0.8445 | 0.6347 | 0.5873 | 2-seed nested 5×3 CV |
| CatBoost clean (500 trees) | 0.7733 ± 0.0002 | 0.8457 | 0.6360 | 0.6004 | Cleaning + deterministic FE |
| **CatBoost clean + fold-local ranks** | **0.7738 ± 0.0005** | **0.8456** | **0.6363** | **0.5916** | 3-seed nested CV; threshold `0.375`; Public `0.78443` |
| LightGBM + CatBoost blend | 0.7742 ± 0.0000 | 0.8466 | 0.6375 | 0.5906 | Rejected (inconsistent on `M07`) |
| LightGBM + Swap-Noise DAE-MLP (50/50) | 0.7743 | 0.8478 | — | — | 5-fold OOF; plug-in `E[F1]` threshold |

Simulated 30%/70% public-private splits yield a public F1 standard deviation of `±0.0096` and a median `|public − private|` gap of `0.008`, confirming that small public leaderboard swings are noise. A leave-one-presentation-out stress test ([`eda/18_presentation_stress.py`](eda/18_presentation_stress.py)) scores pooled F1 `0.7600` (AUC `0.8229`).

## Repository

```
notebooks/   final end-to-end notebooks (train-only CatBoost; LightGBM + DAE-MLP blend)
src/         shared preprocessing, CV utilities, and nested train-only training pipeline
eda/         26 analysis, ablation, stress-test, and audit scripts (see eda/README.md)
docs/        competition context, findings, validation protocol, experiment log, presentation notes
outputs/     EDA figures and summary tables, presentation plots, and audit manifests
results/     saved submissions and probabilities (results/final = audited submission)
```

Each EDA script writes its figures and summary tables to `outputs/eda/<script_name>/`.

## Reproduce

1. Download the competition data from Kaggle into `data/` (`train.csv`, `test.csv`, `sample_submission.csv`). Competition data is not redistributed.
2. Create an environment and install pinned dependencies:
   ```sh
   uv venv .venv
   uv pip install --python .venv/bin/python -r requirements-reproduce.txt
   ```
3. Run [`notebooks/final_train_only.ipynb`](notebooks/final_train_only.ipynb) top-to-bottom (or `.venv/bin/python notebooks/run_final_notebook.py`). Verified on Python 3.13 CPU (~17.5 minutes end-to-end), reproducing [`results/final/submission.csv`](results/final/submission.csv) byte-for-byte (SHA-256 `7e36b66a4e94eb846e83afa3a48ab3e36388bc61fffc9437457be020d4838c66`).
4. To reproduce the LightGBM + Swap-Noise DAE-MLP blend, run [`notebooks/dsco_lgbm_dae_pair_final.ipynb`](notebooks/dsco_lgbm_dae_pair_final.ipynb) top-to-bottom (CUDA GPU recommended for DAE training).

Only competition data was used. No external data, no pretrained models, and no AutoML.

## Team

M. Fachri Alfaridzi · Riantama Putra · Tiara Kusuma W.

## References

- Lipton, Elkan, & Narayanaswamy, *Optimal Thresholding of Classifiers to Maximize F1 Measure*, ECML-PKDD 2014 ([arXiv:1402.1892](https://arxiv.org/abs/1402.1892)).
- Kuzilek, Hlosta, & Zdrahal, *Open University Learning Analytics dataset*, Scientific Data 2017 ([doi:10.1038/sdata.2017.171](https://doi.org/10.1038/sdata.2017.171)).
- Scikit-learn User Guide, *Nested versus non-nested cross-validation* ([scikit-learn.org](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)).
