# Reproduksi metode final

Notebook mandiri: `notebooks/final_train_only.ipynb`. Input hanya tiga CSV panitia:
`train.csv`, `test.csv`, `sample_submission.csv`. Notebook tidak mengimpor script
proyek, membaca probabilitas historis, memuat model lama, atau mengakses internet.

## Lingkungan dan eksekusi

Lingkungan yang dipakai: Python 3.13.17 CPU, dengan versi langsung yang dikunci di
`requirements-reproduce.txt`. Inventaris seluruh paket saat eksperimen tersedia
di `outputs/audit/requirements-lock.txt`.

```sh
uv venv .venv
uv pip install --python .venv/bin/python -r requirements-reproduce.txt
```

Letakkan tiga CSV di `data/` pada root proyek, di `../data` relatif terhadap
notebook, atau satu folder dengan notebook. Pilih kernel yang memiliki paket
tersebut, lalu **Restart Kernel & Run All**. Semua EDA, preprocessing, pelatihan,
pembanding, evaluasi, dan pembuatan CSV dijalankan dari awal. Runtime cukup lama
karena validasi nested dan ablation dihitung ulang, bukan diambil dari cache.

Runner lokal proyek menyediakan kernel sementara di `/tmp`:

```sh
.venv/bin/python notebooks/run_final_notebook.py
```

Jupyter membutuhkan socket localhost. Ini tidak berarti training dilakukan di
server Kaggle. Log dan bukti eksekusi ada di `outputs/audit/notebook_execution.*`.
Notebook yang sudah dieksekusi disimpan kembali beserta output setiap sel.

Eksekusi terverifikasi 31 Oktober 2026: 17 menit 34 detik, sembilan sel kode,
tanpa error; CSV hasil identik dengan kandidat. Public submission 57840543
selesai dengan F1 0,78443. Private belum tersedia. Satu dari tiga kuota dipakai;
tidak ada perubahan model berdasarkan public score.

Builder `notebooks/build_final_train_only.py` menyematkan source yang telah
direview ke notebook. Menjalankan builder akan menghapus output sel notebook;
sesudah regenerasi, jalankan runner lagi untuk menghasilkan versi dieksekusi.

## Metode dan keputusan

CatBoost 500 trees, depth 6, learning rate 0,05, L2 3, CPU delapan thread.
Preprocessing mempertahankan informasi submission tanpa nilai; placeholder
aktivitas dan nilai dibedakan dari pengamatan yang sungguh tersedia. Perbaikan
GGG→M07 didukung signature fitur dan tetap dinyatakan sebagai inferensi.

Rank cohort dipelajari di train fold dari tujuh kolom, menggunakan mid-rank
empirical CDF. Nilai validasi/test hanya ditransformasi terhadap distribusi train;
transformasi sebuah baris tidak bergantung pada baris validasi/test lainnya.
Kategori LightGBM dan imputasi/scaling MLP pembanding juga fit di train fold.

Outer 5-fold stratified grouped CV memakai cohort×target sebagai strata dan hash
fitur identik sebagai group. Inner 3-fold memilih threshold global melalui grid
0,25–0,55 dengan langkah 0,005; kurva F1 dirata-ratakan pada lima titik berdekatan
untuk menghindari pemilihan satu puncak tajam. Outer validation tidak memilih
threshold atau jumlah trees.

Seed 42 dan 137 membandingkan kandidat; 20261031 memeriksa konfirmasi. Semua
perbandingan memakai fold sama per seed. Pemilihan keluarga model masih memakai
CV train sehingga bukan estimasi yang sepenuhnya bebas seleksi.

Inferensi akhir memakai satu model fit pada seluruh train dengan seed 42 yang
ditetapkan sejak protokol awal. Threshold dihitung dari OOF seed 42. Seed lain
tidak dipakai memilih seed terbaik. Averaging final tidak dipakai karena belum
ada bukti terpisah untuk kontribusinya. Perbedaan ukuran train CV dan fit final
adalah keterbatasan yang dinyatakan.

## Artefak dan pemeriksaan

| Lokasi | Isi |
|---|---|
| `outputs/final/submission.csv` | CSV kandidat yang mengikuti ID sample |
| `outputs/final/manifest.json` | Pilihan metode, threshold, versi, input/output hash, gate promosi |
| `outputs/final/oof_probabilities.csv` | Probabilitas train untuk kalibrasi akhir |
| `outputs/final/test_probabilities.csv` | Probabilitas satu model full-train |
| `outputs/experiments/*/summary.json` | Konfigurasi, seed, runtime, metrik global/segmen |
| `outputs/experiments/*/oof.csv` | ID, group, outer fold, target, probabilitas, keputusan nested |
| `outputs/experiments/*/inner_oof.csv` | Indeks train, outer/inner fold, prediksi untuk pemilihan threshold |
| `outputs/experiments/*/test_fold_probabilities.npz` | Probabilitas test per outer fold dan threshold inner |
| `outputs/eda/17_compare_results/` | Metrik seluruh percobaan, paired CI, ablation, konsentrasi error |
| `outputs/eda/18_presentation_stress/` | Holdout presentation, tabel, probabilitas, gambar |
| `outputs/audit/artifact_audit.json` | Pemeriksaan aktual fold, threshold, metrik, notebook, dan kesamaan CSV |
| `outputs/submissions/` | Kuota/deadline aktual, gate sebelum upload, hasil, dan ledger |

`eda/22_artifact_audit.py` menghitung ulang metrik dari probabilitas/keputusan,
memeriksa bahwa inner hanya memuat outer train, menguji group lintas fold, dan
merekonstruksi threshold dari inner. Audit final memerlukan semua sel notebook
telah dieksekusi tanpa error dan CSV notebook identik dengan CSV kandidat.

F1 nested utama adalah 0,773825 ± 0,000477 antar-seed, sedangkan F1 kalibrasi
0,774884 pada threshold 0,375 dihitung setelah memilih threshold pada OOF yang
sama. Keduanya berbeda dari public leaderboard, evaluasi test historis, dan
private leaderboard. Hasil public baru dibaca setelah konfigurasi dan CSV tetap.

SHA256 CSV kandidat:
`7e36b66a4e94eb846e83afa3a48ab3e36388bc61fffc9437457be020d4838c66`.

Asal GT per-course lama dilarang di metode ini. Notebook lama tersebut tetap
berada di workspace untuk audit historis, tetapi tidak menjadi sumber kode,
threshold, atau prediksi notebook final. Tidak ada data/pretrained model eksternal
atau AutoML. Eksperimen, penolakan, dan kegagalan dicatat di
`docs/experiment_log.md`; penafsiran ilmiah ada di `docs/method_notes.md`.
