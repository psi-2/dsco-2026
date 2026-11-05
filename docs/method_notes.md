# Dasar metode dan batas interpretasi

## Pemisahan estimasi dan pemilihan keputusan

F1 sensitif terhadap threshold. Threshold 0,5 tidak otomatis optimal, bahkan
ketika kelas tidak sangat timpang. Untuk probabilitas kondisional yang terkalibrasi,
hasil teoritis menyatakan threshold optimal adalah setengah F1 optimal. Syarat
kalibrasi itu penting; pipeline ini tetap memilih threshold dari inner train dan
tidak memasukkan F1 test historis ke rumus. Lihat
[Lipton, Elkan, dan Narayanaswamy (2014)](https://arxiv.org/abs/1402.1892).

Pemilihan threshold dan evaluasinya pada data yang sama menghasilkan estimasi
optimistis. Outer fold mengevaluasi keseluruhan prosedur yang threshold-nya telah
dipilih di inner fold, sesuai prinsip
[nested CV dalam dokumentasi scikit-learn](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html).
Pemilihan keluarga model setelah membaca outer CV masih memberikan bias seleksi;
karena itu ada seed konfirmasi dan pelaporan keterbatasan tersebut.

## Hipotesis dari data panitia

1. **Representasi missing yang konsisten.** Ketidaksamaan volume dengan jumlah
   empat minggu menunjukkan satu blok placeholder; flag eksplisit membedakannya
   dari aktivitas sungguhan. Delay submission tidak dihapus hanya karena nilai
   belum tersedia. Kebenaran semantik tetap diuji lewat ablation.
2. **Motif dan perubahan engagement.** Status aktif/nonaktif per minggu membentuk
   15 motif yang teramati pada baris aktif. Selisih log volume menangkap penurunan
   relatif tanpa didominasi mahasiswa dengan volume besar. Ini representasi
   deterministik dari agregat yang tersedia, bukan rekonstruksi log kejadian.
   Empat minggu terlalu pendek untuk menganggap estimasi matriks Markov individual
   sebagai proses temporal yang teridentifikasi; fitur transisi diuji langsung.
3. **Partial pooling course.** Kalibrasi logistik memakai logit prediksi global,
   intercept module, dan intercept cohort dengan penalti L2. Penalti menarik
   koreksi kelompok kecil menuju koreksi global, sehingga tidak memerlukan 22
   threshold bebas. Ini hipotesis regularisasi, bukan klaim model Bayesian.
4. **Expert segmen sulit.** GBDT tambahan dilatih hanya pada mahasiswa aktif tanpa
   missed submission. Prediksi specialist dibaurkan 50% dengan global pada segmen
   yang sama, sehingga model spesifik tidak langsung menggantikan global. Berat
   50% dibekukan sebelum evaluasi dan diuji sebagai satu ablation.
5. **MLP dari nol.** Logistic regression lama mendekati GBDT pada AUC; satu MLP
   dengan hidden layer 64/32 diuji untuk pola nonlinear yang halus. Count yang
   miring dilogkan, median dan scaling fit di train fold, kategori di-one-hot-kan.
   Alpha 10 dan early stopping internal hanya memakai subset outer train. Tidak
   ada pretrained weight atau AutoML. Jika gagal, tidak ada tuning lanjutan.

F1 per-segmen tetap memakai keputusan dari threshold global yang dipilih untuk
keseluruhan train. Nilainya bukan F1 maksimum khusus segmen. AUC mendukung diagnosis
ranking; peningkatan AUC saja tidak cukup untuk promosi submission.

## Reproduksibilitas

Paket dikunci di `outputs/audit/requirements-lock.txt`. Input CSV dihash dalam
ringkasan eksperimen. Model baru memakai budget tetap, tidak early stopping pada
outer validation, agar label evaluasi tidak memilih jumlah iterasi. Seed pembagian
dan model diarsipkan, beserta inner/outer fold, OOF, probabilitas test per fold, dan
snapshot kode. Beda hardware/paket dapat mengubah probabilitas dekat threshold.
