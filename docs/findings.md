# DSCO 2026 — EDA & Preprocessing Findings

## Audit lanjutan, 31 Oktober 2026

Tabel lama di bawah adalah catatan historis. Skor optimasi threshold pada OOF yang
sama adalah **skor kalibrasi**, bukan evaluasi prosedur pemilihan threshold.
Kode lama memakai rank gabungan train-test sebelum CV, early stopping pada fold
evaluasi, dan tidak mengelompokkan duplikasi. Eksperimen lanjutan menggunakan
`src/train_only.py`, protokol [protocol_20261031.md](protocol_20261031.md), serta
outer 5-fold / inner 3-fold dengan duplikasi dikelompokkan dan rank fold-local.

Koreksi interpretasi:

- Pernyataan **“ceiling reached” ditarik**. Hasil beberapa model serupa tidak
  membuktikan batas informasi dataset atau batas F1.
- Adversarial AUC sekitar 0,5 tidak membuktikan distribusi train-test sama dan
  tidak menjamin CV akan sama dengan private leaderboard.
- GGG→M07 didukung signature fitur, distribusi aktivitas, dan prediksi classifier
  course; ini inferensi perbaikan label, bukan fakta asal dataset yang diverifikasi.
- Risiko tinggi pada `no_activity` adalah hasil observasi train. Makna “tidak ada
  catatan aktivitas” merupakan interpretasi placeholder, bukan observasi log asli.
- `has_score=0` tidak selalu berarti semua informasi submission adalah placeholder.
  Sembilan baris memiliki weighted score 0, dan sebagian memiliki delay selain -1.
  Pipeline baru mempertahankan count, delay, dan weighted total; hanya kolom nilai
  yang dibersihkan berdasarkan `has_score`, ditambah placeholder per-assessment.
- Klaim “semua rumus benar” terlalu luas. Pemeriksaan baru membuktikan volume
  sama dengan jumlah mingguan, early/late sesuai penjumlahan, dan konsistensi
  active-days pada baris tanpa placeholder; tidak memverifikasi kejadian harian.
- Hari aktivitas mencapai 28: 6.451 baris train aktif berakhir pada hari 28 dan
  16 mulai pada hari 28. Ini membuktikan hari 28 ada, tetapi agregat yang tersedia
  tidak cukup untuk merekonstruksi apakah semua week4 mencakup delapan hari.
- F1 0,783288 adalah evaluasi test historis terpapar; 0,795999 berasal dari
  threshold GT per-course dan tidak boleh menjadi kandidat murni. Public akun
  0,80150 memiliki asal artefak yang belum dapat diaudit di workspace.

`eda/13_question_audit.py` menghasilkan `outputs/eda/13_question_audit/`:
angka, tabel, contoh sebelum/sesudah, dan gambar telah dibaca. Delapan baris
duplikat membentuk empat pasangan murni; tidak ada pasangan yang menyeberang fold.
Rank satu baris validasi tidak berubah ketika ditransformasi sendirian: bukti
bahwa batch validasi tidak digunakan untuk mempelajari distribusi rank.

Hipotesis motif memakai empat status aktif mingguan yang benar-benar tersedia,
log perubahan antarminggu, dan entropi distribusi volume. Tidak ada urutan klik,
status harian, atau kejadian submission individual yang direka. Pada segmen aktif
tanpa missed submission, motif aktif empat minggu memiliki risiko 34,39% (13.166
baris), sedangkan beberapa motif terputus sekitar 50–60%. Hubungan ini belum
membuktikan gain model; dibutuhkan ablation dengan fold sama.

Hasil eksperimen baru dicatat dalam `outputs/experiments/*/summary.json`,
`run.log`, `oof.csv`, `inner_oof.csv`, dan probabilitas test per fold. Ringkasan
perbandingan dibuat oleh `eda/17_compare_results.py`. Tidak ada skor test baru
yang dihitung atau label test yang diakses.

## Hasil baru dengan validasi bertingkat

Metode terpilih adalah CatBoost 500 trees, depth 6, learning rate 0,05, L2 3;
normalisasi kategori, placeholder aktivitas/nilai, fitur rasio/recency, dan tujuh
rank cohort yang fit di train fold. Inferensi memakai **satu model pada seluruh
train, seed 42**. Seed lain memeriksa stabilitas; averaging final tidak dipakai
karena kontribusinya belum dievaluasi terpisah.

| Seed pembagian/model | Baseline 345 trees, F1 evaluasi | Clean+rank 500 trees, F1 evaluasi | Delta |
|---|---:|---:|---:|
| 42 | 0,770889 | 0,773766 | +0,002877 |
| 137 | 0,772829 | 0,774437 | +0,001608 |
| 20261031 (konfirmasi) | 0,772797 | 0,773273 | +0,000476 |

Rerata evaluasi kandidat **0,773825**, SD seed **0,000477**. Setiap keputusan
outer fold memakai threshold dari inner fold. Kalibrasi final dari OOF seed 42
memilih threshold **0,375**, F1 kalibrasi **0,774884**; angka ini bukan evaluasi
independen. Private leaderboard belum tersedia. Belum ada bukti F1 murni >0,80.

Ablation CatBoost dengan **budget sama 500 trees**, seed 42/137:

| Representasi | F1 seed 42 | F1 seed 137 | Keputusan |
|---|---:|---:|---|
| Raw kategori dinormalisasi | 0,772247 | 0,770596 | Lebih lemah dari pipeline terpilih |
| Clean + fitur deterministik | 0,773060 | 0,773517 | Bundle preprocessing membantu pada dua seed |
| Clean + rank fold-local | 0,773766 | 0,774437 | Dipilih; gain rank kecil dan konsisten |
| + motif/transisi empat minggu | 0,773720 | 0,772873 | Ditolak; tidak konsisten |

Bundle clean juga menambahkan fitur recency/rasio; tabel ini tidak mengisolasi
efek setiap kolom atau sembilan pengecualian submission. Pada LightGBM, cleaning
dan rank tidak konsisten membantu. Preprocessing yang masuk akal tidak otomatis
menaikkan semua keluarga model. CI bootstrap perbandingan utama terhadap baseline
masih mencakup nol; tidak ada klaim signifikansi atau jaminan private meningkat.

Hipotesis tambahan yang ditolak:

- Mean LightGBM+CatBoost: F1 sekitar 0,7742 pada dua seed, tetapi M07 turun 0,0071
  pada seed 137 dan tidak mengungguli CatBoost secara konsisten.
- Kalibrasi intercept module/cohort dengan L2 C=0,1 atau 1: M07 turun 0,015–0,018
  pada seed 137. Tidak ada threshold per-course dari GT yang digunakan.
- Expert segmen aktif tanpa missed submission: F1 0,772452 / 0,772832;
  gain tidak konsisten dan M07 turun pada seed kedua.
- MLP 64/32 dari nol: screening F1 0,762558; ditolak tanpa tuning lanjutan.
- Routing M07 ke model tanpa rank: F1 0,774014 / 0,774544; gain rata-rata terhadap
  satu CatBoost hanya 0,000177, belum membenarkan model tambahan.

Presentation holdout (`eda/18_presentation_stress.py`) menghasilkan F1 pooled
**0,760041**, AUC **0,822887**; F1 P11/P12/P21/P22 masing-masing
0,779571 / 0,743127 / 0,781128 / 0,747400. Rank memakai fallback distribusi train
global untuk cohort yang belum terlihat. Hasil lebih lemah pada presentation
baru membatasi klaim transfer; target kompetisi memiliki cohort yang sama di
train/test, sehingga ini pemeriksaan tambahan, bukan pengganti validasi utama.

Artefak final di `outputs/final/`, notebook mandiri
`notebooks/final_train_only.ipynb`, log eksekusi `outputs/audit/`, dan bahan
presentasi `docs/presentation.md`. Status eksekusi/unggahan harus dilihat dari
audit dan arsip submission aktual, bukan hanya keberadaan file.

Hasil aktual 31 Oktober: notebook dieksekusi pada kernel baru selama 1.054,23 detik
(17 menit 34 detik), sembilan sel kode tanpa error. CSV notebook identik byte demi
byte dengan CSV kandidat. Audit 31 run selesai lulus. Submission **57840543** pada
20.53 WIB selesai dengan **public F1 0,78443**. Ini memakai 1/3 kuota; sisa dua
tidak dipakai karena tidak ada kandidat berikutnya yang memenuhi bukti promosi.
Tidak ada tuning setelah skor dibaca. Public >0,80 belum tercapai; private belum
tersedia. Nilai public historis akun yang lebih tinggi tidak otomatis membuktikan
metode lama lebih baik karena asal artefak dan paparan test belum dapat diaudit.

## Catatan historis (sebelum audit)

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
| `12_enhance` | Last ideas | Prune 13 zero-SHAP feats 0.8474, +48 cohort pct/z feats 0.8476, LR stacking 0.8483 = mean blend 0.8482. All within ±0.0003. | Hipotesis ceiling lama ditarik; belum diuji dengan protokol validasi baru. |

Notebook: `notebooks/build_dsco.py` → `notebooks/dsco_at_risk.ipynb` (Kaggle GPU T4 x2).
