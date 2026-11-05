# Log eksperimen

## Sebelum 31 Oktober 2026

Hasil lama tercatat di tabel historis `docs/findings.md`, notebook `v1`,
`outputs/eda/07_ablation/ablation.csv`, dan log `outputs/eda/11_tune/`.
Rangkaian tersebut sudah menguji raw/flag/clean/zero-fill, penambahan rank cohort,
LightGBM/XGBoost/CatBoost/logistic regression, tuning Optuna, feature pruning,
penambahan rank/z-score, dan stacking logistik. Karena protokol berbeda, skor
tersebut tidak langsung dipakai untuk mempromosikan kandidat baru.

Notebook global: F1 kalibrasi OOF 0,772758, test historis 0,783288.
Notebook per-course GT: 0,795999; ditolak untuk deployment sah karena threshold
berasal dari label test. Public tertinggi historis akun 0,80150: asal konfigurasi
dan CSV tidak tersedia, sehingga tidak dipromosikan.

## 31 Oktober 2026: eksekusi lokal

- Pembacaan seluruh `eda/`, `src/`, builder, tiga notebook, log tuning dan output.
  Semua gambar EDA diperiksa melalui `outputs/audit/previous_figures.png` dan
  inspeksi gambar utama secara terpisah.
- Dependensi awal tidak tersedia. Percobaan instalasi pertama gagal karena lokasi
  cache read-only, lalu DNS sandbox. Instalasi selesai setelah izin jaringan
  diberikan, memakai cache `/tmp/dsco-uv-cache` dan virtualenv lokal `.venv`.
- Kaggle CLI awal gagal DNS sandbox; setelah izin jaringan, riwayat dan deadline
  diarsipkan pada `outputs/audit/kaggle_*_initial.csv`. Tidak ada submission hari ini
  pada pemeriksaan awal. Deadline 23.59.59 WIB.
- EDA 13 menemukan sembilan pengecualian submission tanpa nilai; menegaskan empat
  pasangan duplikat, konsistensi volume, hari 28, dan perbedaan motif engagement.
- Validasi baru dipublikasikan sebelum membaca hasil di `docs/protocol_20261031.md`.
  Baseline `cat_raw_*_legacy` memakai 345 iterasi historis dengan normalisasi label
  deterministik baru; ini bukan reproduksi bitwise notebook global lama.
- Eksekusi model mengikuti `eda/15_run_plan.py` secara berurutan. Setiap proses
  dimulai/diakhiri dengan exit code di `outputs/experiments/execution.jsonl`, log
  fold tersedia di direktori kandidat masing-masing. Baseline pertama dijalankan
  langsung sebelum orchestrator dan tercatat di log fold beserta summary.
- Penambahan expert ke daftar rencana dilakukan ketika orchestrator pertama sudah
  berjalan. Daftar yang telah dimuat proses pertama tidak berubah; eksperimen
  expert harus dijalankan terpisah setelah proses tersebut selesai.

Tabel metrik aktual, delta berpasangan, interval bootstrap, dan breakdown kesalahan
dihasilkan dari artefak selesai oleh `eda/17_compare_results.py`, bukan diketik
ulang dari ingatan. Keputusan diterima/ditolak dan hasil akhir akan ditambahkan
setelah rangkaian eksperimen serta pemeriksaan seed selesai.

Hasil tahap kedua: CatBoost clean+rank pada seed 42/137 memperoleh F1 evaluasi
0,773766 / 0,774437, dibanding baseline 345 trees 0,770889 / 0,772829. Ini
perbandingan pipeline keseluruhan, bukan bukti kausal rank karena budget trees
berbeda. Follow-up `eda/20_followup_plan.py` menguji CatBoost raw/clean 500 trees
pada fold yang sama untuk menghilangkan confound tersebut; juga menguji expert
segmen sulit pada kedua seed dan satu screening MLP. Rencana ditulis sebelum
hasil follow-up dibaca. Kalibrasi course C=0,1/1 dan ensemble telah selesai;
peningkatan global tidak konsisten dan beberapa menurunkan M07 pada seed kedua.

Follow-up selesai: expert segmen sulit gagal memberi peningkatan yang konsisten;
MLP screening F1 0,762558 vs baseline 0,770889, sehingga ditolak tanpa seed kedua.
CatBoost raw 500 trees F1 0,772247 / 0,770596; clean 500 trees 0,773060 / 0,773517;
clean+rank 500 trees 0,773766 / 0,774437. Rank meningkatkan global pada kedua seed,
tetapi clean tanpa rank lebih baik pada M07 (0,593976 / 0,606863 dibanding
0,591218 / 0,591980). Sebelum seed konfirmasi dibuka, satu hipotesis tambahan
dibekukan: route M07 ke clean tanpa rank dan course lain ke clean+rank. Satu
threshold global dipilih dari inner prediksi yang diroute sama; tidak ada
threshold course, pencarian label test, atau penyesuaian terhadap public score.

Routing M07 memperoleh F1 0,774014 / 0,774544, hanya +0,000248 / +0,000107
terhadap CatBoost clean+rank. Kenaikan rata-rata 0,000177 belum membenarkan dua
model; ditolak untuk promosi sesuai prinsip kontribusi ensemble. Shortlist
konfirmasi dibekukan sebelum seed 20261031 dibuka: baseline 345 trees dan
CatBoost clean+rank 500 trees. Tidak ada tuning lanjutan berdasarkan konfirmasi.

Konfirmasi lolos: F1 0,773273 vs baseline 0,772797, M07 +0,007319, segmen sulit
-0,002929 (di dalam batas -0,005). Rerata tiga seed 0,773825, SD 0,000477.
Draft inferensi awal merata-ratakan probabilitas CV antarseed (CSV SHA
`c8261b7eb749d10723296662b3144aba3ef42ab8e3bff5e96b2570e836f02625`), tetapi
belum memiliki evaluasi terpisah untuk kontribusi averaging. Draft ini **tidak
dikirim** dan diganti sebelum melihat public score. Inferensi final mengikuti
estimator yang dievaluasi: satu CatBoost 500 trees dilatih pada seluruh train,
seed 42 yang telah ditetapkan sejak protokol awal; threshold dari OOF seed 42.
Seed 137/20261031 dipakai untuk stabilitas/konfirmasi, bukan memilih seed terbaik.
Tidak ada klaim gain ensemble yang belum diuji. Perbedaan ukuran train CV dan
fit final tetap dinyatakan sebagai batas evaluasi standar.

Uji notebook pertama berhenti sebelum kernel dimulai karena sandbox menolak
socket localhost (`PermissionError: Operation not permitted`). Setelah izin
eksekusi lokal diberikan, kernel baru berhasil dimulai. Ini kegagalan lingkungan,
bukan kegagalan training; tidak ada model yang dilatih pada percobaan kernel yang
gagal. Reproduksi dari notebook sengaja mengulang eksperimen inti karena bukti
Restart & Run All dan kesamaan CSV adalah deliverable yang diminta.

Notebook selesai 20.45.32 WIB dalam 1.054,23 detik, sembilan sel kode tanpa error;
SHA256 notebook `1311ba1965d6207bdd1139de33b03baa6f6ccefa7fb4d34f6ff796485bd40582`.
CSV final dan hasil notebook identik:
`7e36b66a4e94eb846e83afa3a48ab3e36388bc61fffc9437457be020d4838c66`.
Audit aktual atas 31 run memverifikasi metrik, group, inner/outer fold,
rekonstruksi threshold, probabilitas per-fold, dan format submission.

Gate sebelum upload lolos: tanggal 31 Oktober WIB, deadline 23.59.59 WIB,
kuota aktual tiga, belum ada submission hari ini. Upload satu kandidat diterima
sebagai ref **57840543**, 20.53.00 WIB; status COMPLETE, **public F1 0,78443**.
CLI mengonfirmasi numToday=1, numAllowedNow=2. Tidak ada eksperimen atau tuning
setelah public score dibaca. Tidak ada kandidat lanjutan yang terbukti cukup
lebih baik dari kandidat ini; dua kuota tersisa tidak dihabiskan untuk variasi.
Public >0,80 belum tercapai dan private belum tersedia. Riwayat, kuota, pesan,
hash CSV/notebook, dan hasil diarsipkan dalam `outputs/submissions/`.
