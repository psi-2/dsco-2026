# Audit penyerahan 31 Oktober 2026

| Persyaratan | Bukti aktual |
|---|---|
| Audit baseline/riwayat sebelum eksperimen | `docs/protocol_20261031.md`, `docs/experiment_log.md`, `outputs/audit/historical_artifacts.json`; GT threshold lama tidak menjadi input pipeline baru |
| Hanya data panitia, lokal, tanpa pretrained/AutoML | Tiga input CSV dihash; source mandiri notebook dan `src/train_only.py`; semua model fit CPU lokal |
| EDA berbasis pertanyaan dan gambar | `eda/13_question_audit.py`, output angka/contoh/gambar; analisis residual di `eda/17_compare_results.py`; gambar sudah diperiksa |
| Preprocessing dan ablation | Tabel sebelum/sesudah dan contoh baris EDA 13; ablation CatBoost 500 trees raw/clean/rank/motif pada fold sama; paired component CI |
| Duplikasi, strata, statistik fold-local | `outputs/audit/artifact_audit.json`: 31 run PASS; group dihitung ulang dari fitur, inner hanya memuat outer train, threshold direkonstruksi dari inner |
| Threshold terpisah dari evaluasi | Outer 5-fold / inner 3-fold; skor evaluasi nested dan kalibrasi dilaporkan terpisah; outer tidak early stopping |
| Hipotesis kreatif dan penolakan | Motif/transisi, partial pooling course, expert segmen sulit, MLP, routing M07 diuji; alasan penolakan dan kontribusi dicatat |
| Stabilitas dan segmen penting | Seed 42/137 + konfirmasi 20261031, precision/recall/AUC/runtime, F1 aktif/sulit/M07/no-activity, presentation holdout |
| Submission sah dan kuota | `outputs/submissions/gate.json`, `submit.log`, `post_history.csv`, `post_limits.json`, `ledger.json`; ref 57840543 COMPLETE, public 0,78443, numToday=1, remaining=2 |
| CSV 6.502 baris dan urutan ID sample | Audit final PASS, kolom `id,at_risk`, label binary, ID unik/sesuai sample, SHA256 di manifest/ledger |
| Notebook mandiri Restart & Run All | Kernel baru, 1.054,23 detik, sembilan sel kode tanpa error; `outputs/audit/notebook_execution.json` |
| CSV dapat direproduksi dari notebook | CSV notebook identik byte demi byte dengan CSV yang dikirim; SHA256 `7e36b66a4e94eb846e83afa3a48ab3e36388bc61fffc9437457be020d4838c66` |
| Arsip konfigurasi/fold/seed/versi/probabilitas/hash | `outputs/experiments/`, `outputs/final/`, lock paket, audit hash source/notebook, dan indeks paket arsip |
| Ringkasan presentasi | `docs/presentation.md`, diagram PNG/SVG, ablation, confusion matrix, stabilitas seed, batas transfer |

Public >0,80 belum tercapai. Private belum tersedia. Skor test historis dan
public lama tidak diperlakukan sebagai evaluasi baru atau digunakan untuk tuning.
Klaim ceiling lama ditarik. Tidak ada eksperimen, variasi submission, atau tuning
berdasarkan public baru. Dua kuota tersisa tidak digunakan tanpa kandidat yang
memiliki peningkatan validasi yang cukup. Tidak ada pekerjaan hari berikutnya
yang dijadwalkan.
