# Bahan presentasi final DSCO 2026

## 1. Masalah dan metrik

Deteksi risiko akademik dari empat minggu pertama, dengan F1 binary kelas
`at_risk=1`. Target penelitian adalah generalisasi ke private leaderboard,
bukan pencocokan label test. Dataset panitia: 26.086 train dan 6.502 test.

## 2. Masalah data yang terukur

- 3.737 baris train mempunyai satu blok aktivitas placeholder; risiko train 95,21%.
- Nilai tidak tersedia pada 10.046 baris; sembilan baris tetap menyimpan informasi
  submission di luar placeholder. Karena itu delay/count tidak dihapus otomatis.
- Empat pasangan fitur identik dikelompokkan agar tidak menyeberang fold.
- Hari 28 teramati; agregat tidak mengungkap urutan klik atau aktivitas harian.
- GGG→M07 merupakan inferensi berdasarkan signature fitur, bukan GT test.

Tampilkan `outputs/eda/13_question_audit/audit.png` dan contoh sebelum/sesudah.

## 3. Ide dan alur

Metode terpilih: **cat_clean_rank**. Kontribusi yang dapat dipertanggungjawabkan adalah
aturan data yang eksplisit, statistik fold-local, pemisahan threshold dari
evaluasi, dan pemeriksaan segmen sulit. Tidak diklaim sebagai algoritme baru.
Motif, partial pooling, dan expert diuji sebagai hipotesis yang dapat ditolak.

![Alur metode](../outputs/eda/21_presentation/flow.png)

## 4. Validasi dan ablation

Outer 5-fold StratifiedGroupKFold, inner 3-fold untuk threshold. Semua kandidat
memakai fold/seed sama; tidak early stopping pada outer validation. Seed 42/137
untuk perbandingan; 20261031 untuk konfirmasi. Perbandingan 345 vs 500 trees
adalah perubahan pipeline; ablation preprocessing CatBoost memakai 500 trees
yang sama agar efek trees tidak diklaim sebagai efek cleaning/rank.

| Metode | F1 evaluasi | SD seed | AUC | F1 sulit | F1 M07 |
|---|---:|---:|---:|---:|---:|
| route_m07 | 0.774279 | 0.000265 | 0.845714 | 0.636407 | 0.597289 |
| blend_rank | 0.774196 | 0.000048 | 0.846636 | 0.637487 | 0.590640 |
| cat_clean_rank | 0.774101 | 0.000336 | 0.845594 | 0.636296 | 0.591599 |
| pooled_rank_c1 | 0.774010 | 0.000527 | 0.846629 | 0.636378 | 0.584925 |
| pooled_rank_c01 | 0.773833 | 0.000086 | 0.846636 | 0.636892 | 0.581936 |
| lgb_raw | 0.773385 | 0.000200 | 0.845025 | 0.634812 | 0.586573 |
| cat_motif_rank | 0.773297 | 0.000424 | 0.845319 | 0.635203 | 0.588746 |
| cat_clean | 0.773289 | 0.000228 | 0.845663 | 0.636031 | 0.600420 |
| lgb_clean | 0.772852 | 0.001193 | 0.845189 | 0.635604 | 0.592939 |
| lgb_expert_motif_rank | 0.772642 | 0.000190 | 0.845522 | 0.634984 | 0.586035 |
| lgb_clean_rank | 0.772277 | 0.000156 | 0.844939 | 0.635392 | 0.581753 |
| lgb_motif_rank | 0.772207 | 0.000644 | 0.845158 | 0.634326 | 0.583626 |
| cat_raw_legacy | 0.771859 | 0.000970 | 0.844483 | 0.634679 | 0.587252 |
| cat_raw | 0.771422 | 0.000826 | 0.844438 | 0.633813 | 0.585357 |

Screening satu seed (tidak cukup untuk promosi):
                      f1   hard_f1    m07_f1
method                                      
mlp_motif_rank  0.762558  0.621005  0.585034

Error bar merupakan variasi dua seed, bukan interval kepercayaan generalisasi.
SD menggunakan ddof=0. Inferensi final melatih satu model pada seluruh train;
threshold berasal dari OOF seed 42, dan seed lain hanya memeriksa stabilitas.
Interval bootstrap berpasangan tersimpan di
`outputs/eda/17_compare_results/paired_vs_baseline.csv`; beberapa interval mencakup
nol, sehingga kenaikan kecil tidak diklaim pasti atau signifikan.

![Ablation](../outputs/eda/21_presentation/ablation.png)

## 5. Hasil terpilih

- F1 evaluasi nested per seed: [0.77376576081355, 0.774437131970904, 0.7732726520479933].
- Rerata F1: 0.773825; SD seed: 0.000477.
- Threshold inferensi dihitung dari OOF train: 0.375000.
- F1 sesudah pemilihan threshold pada OOF yang sama adalah skor kalibrasi,
  bukan pengganti skor nested di atas.
- CSV: 6.502 baris `id,at_risk`, SHA256 `7e36b66a4e94eb846e83afa3a48ab3e36388bc61fffc9437457be020d4838c66`.

![Evaluasi](../outputs/eda/21_presentation/evaluation.png)

Submission 57840543 selesai, public F1 0.78443; 1 dari 3 submission hari ini digunakan. Private belum tersedia. Tidak ada perubahan metode setelah skor public dibaca.
Hasil dan status diarsipkan di `outputs/submissions/ledger.json`.
Nilai public tidak digunakan untuk memilih fitur, metode, atau threshold.

## 6. Keterbatasan dan hal yang tidak diklaim

Test pernah dilihat dalam pekerjaan terdahulu. Skor 0,783288 adalah evaluasi test
historis; 0,795999 memakai threshold GT dan tidak digunakan. Public historis
akun 0,80150 belum memiliki artefak yang dapat diaudit. Laporan pengguna tentang
top-1 0,99902 memakai GT belum diverifikasi. Semua angka itu berbeda dari CV baru.

Belum ada bukti bahwa F1 murni di atas 0,80 tercapai atau mustahil tercapai.
Kesamaan hasil beberapa model tidak membuktikan ceiling. Pemilihan kandidat
berdasarkan CV tetap mempunyai bias seleksi; seed tambahan bukan holdout baru.
Presentation holdout menguji perpindahan cohort, bukan distribusi utama test
yang memiliki cohort sama. Data tidak menyediakan identitas mahasiswa untuk
menjamin pemisahan orang lintas presentation.

Stress test presentation menghasilkan F1 pooled 0,760041 dan AUC 0,822887;
F1 P11/P12/P21/P22 masing-masing 0,779571 / 0,743127 / 0,781128 / 0,747400.
Hasil ini dihitung tanpa label presentation yang di-hold-out untuk pemilihan
threshold; log dan gambar berada di `outputs/eda/18_presentation_stress/`.

## 7. Pertanyaan juri yang perlu dijawab

Mengapa threshold bukan 0,5? Karena fungsi tujuan F1 berbeda dari akurasi;
threshold dipilih melalui inner validation. Mengapa tidak threshold bebas per
course? Itu menambah varians dan tidak didukung evaluasi train yang stabil.
Mengapa model sederhana? Komponen tambahan hanya dipakai jika kontribusinya
konsisten, termasuk pada segmen sulit dan M07.

Dasar metodologi: [nested CV scikit-learn](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)
dan [Lipton dkk., 2014](https://arxiv.org/abs/1402.1892). Literatur hanya digunakan
untuk dasar metode, tidak sebagai dataset pelatihan atau sumber label.
