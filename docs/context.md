# Data Science Club Olympiads

Beyond the Data Horizon: Decoding the Future of Education

## Overview

**Data Science Club Olympiads (DSCO) 2026**, yang diselenggarakan oleh Data Science Club Binus University, menantang peserta untuk membangun model *machine learning* yang mampu memprediksi apakah seorang mahasiswa memiliki risiko kegagalan akademik berdasarkan data demografi, performa akademik, dan pola aktivitas belajar online. Seluruh informasi yang digunakan hanya diambil dari 4 minggu pertama waktu perkuliahan, sehingga model harus mampu mendeteksi risiko *dropout* secepat mungkin saat masih ada waktu untuk membantu mahasiswa tersebut. Peserta diharapkan mengeksplorasi data, membangun fitur yang relevan, dan melatih model klasifikasi terbaik untuk menyelesaikan permasalahan ini.

### Evaluation

F1 Score digunakan sebagai metrik evaluasi untuk mengukur keseimbangan antara precision dan recall. F1 Score merupakan harmonic mean dari kedua metrik tersebut, sehingga memberikan penilaian terhadap kemampuan model dalam menghasilkan prediksi positif yang tepat sekaligus menemukan sebanyak mungkin data positif yang sebenarnya.

F1 SCORE :

F_1 = 2 \times \frac{precision \times recall}{precision + recall}

PRECISION :\
precision = \frac{TP}{TP + FP}

RECALL:

recall = \frac{TP}{TP + FN}

## Submission File

File submission harus berisi prediksi model untuk setiap data pada test set. Setiap baris merepresentasikan satu observasi pada data uji dan harus mengikuti format serta urutan ID yang telah ditentukan. Kolom target berisi hasil prediksi kelas dari model :
```apache
id,at_risk
2,0
5,0
6,1
etc.
```

## Dataset Description

Keberhasilan mahasiswa dalam menyelesaikan studi tidak hanya dipengaruhi oleh kemampuan akademik, tetapi juga oleh berbagai faktor seperti latar belakang pendidikan, beban studi, pola aktivitas belajar, partisipasi dalam asesmen, dan perkembangan performa dari waktu ke waktu.

Dalam kompetisi ini, peserta ditantang untuk membangun model machine learning yang dapat memprediksi apakah seorang mahasiswa termasuk dalam kategori berisiko (at risk) atau tidak berdasarkan karakteristik dan pola aktivitas pembelajaran yang tersedia.

## File-file yang Disediakan

- **train.csv** - data untuk pelatihan model
- **test.csv** - data untuk pengujian model
- **sample_submission.csv** - contoh file pengumpulan/submisi dengan format yang benar

## Informasi Fitur

- `id`: ID unik untuk setiap baris data.
- `code_module`: Kode anonim modul/course.
- `code_presentation`: Kode anonim presentation/intake.
- `gender`: Jenis kelamin mahasiswa.
- `region`: Kategori anonim wilayah mahasiswa.
- `highest_education`: Pendidikan tertinggi sebelum mengikuti course.
- `imd_band`: Kategori socioeconomic deprivation wilayah mahasiswa.
- `age_band`: Kelompok usia mahasiswa.
- `num_of_prev_attempts`: Jumlah percobaan sebelumnya pada modul yang sama; 0 = pertama kali.
- `studied_credits`: Jumlah credit yang sedang diambil mahasiswa.
- `disability`: Indikator disability yang tercatat.
- `module_presentation_length`: Durasi course/presentation dalam hari.
- `registration_days_from_start`: Hari registrasi relatif terhadap awal course; nilai negatif = registrasi sebelum course dimulai.
- `assessments_due_total`: Jumlah semua assessment yang sudah mencapai deadline sampai Week 4.
- `assessments_due_Assessment_1`: Jumlah Assessment 1 yang sudah mencapai deadline sampai Week 4.
- `assessments_due_Assessment_2`: Jumlah Assessment 2 yang sudah mencapai deadline sampai Week 4.
- `submitted_count`: Jumlah assessment yang benar-benar disubmit sampai cutoff.
- `late_submission_count`: Jumlah submission yang terlambat; merupakan subset dari submitted_count.
- `avg_score`: Rata-rata score yang sudah tersedia/dinilai.
- `median_score`: Nilai tengah dari score yang sudah tersedia.
- `max_score`: Score tertinggi yang diperoleh mahasiswa.
- `min_score`: Score terendah yang diperoleh mahasiswa.
- `score_std`: Variasi score; semakin besar nilainya, semakin tidak konsisten performa mahasiswa.
- `avg_submission_delay`: Rata-rata selisih waktu submission terhadap deadline; negatif = lebih awal, positif = terlambat.
- `median_submission_delay`: Nilai tengah dari submission delay.
- `max_submission_delay`: Submission dengan keterlambatan paling tinggi relatif terhadap deadline.
- `min_submission_delay`: Submission yang paling awal relatif terhadap deadline.
- `weighted_score_total`: Total score berbobot, dihitung sebagai score × weight / 100.
- `score_trend`: Arah perubahan score dari waktu ke waktu; positif = naik, negatif = turun, sekitar 0 = stabil.
- `score_Assessment_2`: Rata-rata score Assessment 2.
- `weighted_score_Assessment_2`: Total weighted score dari Assessment 2.
- `submission_delay_Assessment_2`: Rata-rata submission delay pada Assessment 2.
- `submitted_Assessment_2`: Jumlah Assessment 2 yang disubmit.
- `score_Assessment_1`: Rata-rata score Assessment 1.
- `weighted_score_Assessment_1`: Total weighted score dari Assessment 1.
- `submission_delay_Assessment_1`: Rata-rata submission delay pada Assessment 1.
- `submitted_Assessment_1`: Jumlah Assessment 1 yang disubmit.
- `assessment_completion_rate_Assessment_2`: Persentase Assessment 2 yang disubmit dari seluruh Assessment 2 yang sudah due; dihitung sebagai submitted_Assessment_2 / assessments_due_Assessment_2.
- `assessment_completion_rate_Assessment_1`: Persentase Assessment 1 yang disubmit dari seluruh Assessment 1 yang sudah due; dihitung sebagai submitted_Assessment_1 / assessments_due_Assessment_1.
- `assessment_completion_rate`: Persentase seluruh assessment yang disubmit dari semua assessment yang sudah due.
- `no_submission_by_cutoff`: Indikator apakah terdapat assessment yang sudah due tetapi belum ada submission; 1 = ada, 0 = tidak.
- `has_score`: Indikator apakah mahasiswa sudah memiliki minimal satu score; 1 = sudah ada, 0 = belum ada.
- `interaction_volume`: Total volume interaksi selama Week 1–4.
- `active_days`: Jumlah hari dengan minimal satu interaksi.
- `unique_sites`: Jumlah material/site berbeda yang diakses.
- `unique_activity_types`: Jumlah tipe aktivitas berbeda yang digunakan.
- `avg_daily_interactions`: Rata-rata jumlah interaksi per active day.
- `max_daily_interactions`: Jumlah interaksi terbanyak dalam satu hari.
- `interaction_variability`: Variasi jumlah interaksi antarhari.
- `first_activity_day`: Hari pertama mahasiswa aktif dalam Day 0–27.
- `last_activity_day`: Hari terakhir mahasiswa aktif dalam Day 0–27.
- `week1_interactions`: Total interaksi pada Week 1 (Day 0–6).
- `week2_interactions`: Total interaksi pada Week 2 (Day 7–13).
- `week3_interactions`: Total interaksi pada Week 3 (Day 14–20).
- `week4_interactions`: Total interaksi pada Week 4 (Day 21–27).
- `interaction_trend`: Arah perubahan interaksi selama Week 1–4; positif = naik, negatif = turun.
- `early_interactions`: Total interaksi selama Week 1–2.
- `late_interactions`: Total interaksi selama Week 3–4.
- `late_to_early_interactions_ratio`: Rasio jumlah interaksi pada periode akhir terhadap periode awal, dihitung sebagai late_interactions / early_interactions.
- `avg_interactions_per_active_day`: Rata-rata interaksi per hari aktif, dihitung sebagai interaction_volume / active_days.
- `active_weeks`: Jumlah minggu dari Week 1–4 yang memiliki setidaknya satu interaksi.
- `avg_interactions_per_active_week`: Rata-rata interaksi per minggu aktif, dihitung sebagai interaction_volume / active_weeks.
- `activity_span_days`: Rentang aktivitas mahasiswa dari hari pertama hingga hari terakhir aktif, dihitung sebagai last_activity_day - first_activity_day.

## Competition Rules

## KETENTUAN :

- Nama tim di Kaggle harus sama dengan nama tim saat registrasi dan tidak boleh mengandung SARA.
- Setiap peserta wajib tergabung dalam 1 tim pada Kaggle & hanya 1 akun resmi yang diperbolehkan untuk melakukan seluruh proses pengumpulan (submission). Dengan demikian, anggota tim tidak diperkenankan mengumpulkan secara individual menggunakan akun terpisah.
- Setiap tim dapat melakukan submission dan melakukan pengecekan performa model dengan maksimal 3 submission per hari.
- Peserta dilarang menggunakan dataset eksternal selain yang disediakan panitia.
- Peserta hanya diperbolehkan untuk menggunakan bahasa python dalam mengerjakan kompetisi ini.
- Peserta diperbolehkan menggunakan library Python selama tidak termasuk AutoML dan tidak melanggar ketentuan kompetisi
- Peserta harus melatih model sendiri menggunakan dataset yang telah disediakan oleh panitia.
- Data pada public leaderboard adalah 30%, sedangkan pada private leaderboard adalah 70% dari keseluruhan data testing.
- Hasil private leaderboard hanya tampil setelah babak penyisihan selesai dan top 10 finalist akan diambil 100% dari hasil private leaderboad.
- 15 tim dengan peringkat tertinggi berdasarkan Private Leaderboard wajib mengumpulkan link Google Drive berisi notebook final dan CSV yang digunakan dalam penentuan leaderboard melalui Google Form yang diberikan panitia pada hari terakhir babak penyisihan. Peserta dapat melihat hasil private leaderboard pada 1 November 2026 dan wajib mengumpulkan form maksimal pada 1 November 2026 pukul 23:59 WIB.
- Apabila terdapat ketidaksesuaian antara hasil prediksi dengan notebook yang dikirimkan atau adanya unsur plagiarisme dengan tim lain maka panitia/juri berhak menggugurkan peserta.
- Notebook yang dikumpulkan wajib minimal memuat proses EDA, Preprocessing, pemilihan model, dan evaluasi model.

## PERATURAN SUBMISSION :

- Submission pada link Kaggle harus berbentuk file.csv dengan format: 1.Kolom ID 2. Kolom Prediction
- 15 Peserta dengan ranking private leaderboard tertinggi juga diminta untuk mengumpulkan Notebook dari model yang sudah dibuat dengan format .ipynb dan sudah dijalankan. File tersebut diletakkan di dalam 1 folder Drive bersama dengan file .csv yang digunakan dalam penentuan leaderboard di Kaggle, yang kemudian link nya akan dikumpulkan ke Submission Form yang akan disediakan oleh panitia sebelum 1 November 2026 pukul 00.00 WIB. Submission harus dikumpulkan paling lambat tanggal 1 November 2026 pada pukul 23.59 WIB. Submission setelah batas waktu yang ditentukan tidak akan dinilai dan calon finalist dianggap gugur.
- Peserta dilarang mengirimkan file ipynb yang masih error (HARUS BISA DI RUN ALL).